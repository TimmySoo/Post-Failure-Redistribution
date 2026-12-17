#!/usr/bin/env python3
"""Recreate only the passing-network workflow described in SPORTS_NETWORKS_DOCUMENTATION.docx.

Dependencies: numpy, pandas, matplotlib, and networkx.
NBA data retrieval also requires nba_api (pip install nba_api).

Required passes CSV columns:
  season, team_id, game_id, game_date, game_type, passer_id, receiver_id, passes
Required minutes CSV columns:
  season, team_id, game_id, game_date, game_type, player_id, minutes
Optional players CSV columns:
  player_id, name, position

The script builds the first-20-game hub, minute forecast, separate
sender/receiver role shares, predicted and delete-hub networks, entropy and
connection errors, and circular network figures.

The regular-season workflow can be run directly from NBA Stats with --mine-seasons.
Playoff training and absence game IDs can be supplied with --playoff-cases-csv.
Required columns are season, team_id, case, training_game_ids, and
absence_game_ids. Separate game IDs with semicolons. NBA responses are cached
so an interrupted run can resume without repeating successful requests.

Example:
  python documented_sports_networks.py --mine-seasons 2024-25 \\
      --output-dir output

CSV mode remains available:
  python documented_sports_networks.py --passes-csv passes.csv \\
      --minutes-csv minutes.csv --players-csv players.csv --output-dir output
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd


RATE_PRIOR_MINUTES = 48.0
HISTORICAL_PRIOR_GAMES = 5.0
TEAM_MINUTES = 240.0
PLAYER_MINUTES_CAP = 48.0
_LAST_NBA_REQUEST = 0.0


def _require_columns(frame: pd.DataFrame, required: set[str], label: str) -> None:
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"{label} is missing required columns: {sorted(missing)}")


def _normalise(values: np.ndarray, fallback: np.ndarray | None = None) -> np.ndarray:
    values = np.asarray(values, dtype=float).copy()
    values[~np.isfinite(values)] = 0.0
    values = np.maximum(values, 0.0)
    if values.sum() <= 0 and fallback is not None:
        values = np.asarray(fallback, dtype=float).copy()
        values[~np.isfinite(values)] = 0.0
        values = np.maximum(values, 0.0)
    total = float(values.sum())
    if total <= 0:
        raise ValueError("Cannot normalize a vector with no positive eligible weight.")
    return values / total


def _stable_id_key(value: str) -> tuple[int, int | str]:
    value = str(value)
    try:
        return (0, int(value))
    except ValueError:
        return (1, value)


def _position_set(value: object) -> set[str]:
    if pd.isna(value):
        return set()
    return {part.strip().upper() for part in re.split(r"[,;|/]", str(value)) if part.strip()}


def _appeared_value(value: object, minutes: float) -> bool:
    if pd.isna(value):
        return float(minutes) > 0
    return str(value).strip().lower() in {"1", "1.0", "true", "yes", "y"}


def _matrix(edges: pd.DataFrame, games: set[str], ids: list[str]) -> np.ndarray:
    """Aggregate the directed pass counts for a selected set of game IDs."""
    n = len(ids)
    out = np.zeros((n, n), dtype=float)
    if not games or edges.empty:
        return out
    ix = {pid: i for i, pid in enumerate(ids)}
    selected = edges[edges.game_id.isin(games)]
    for row in selected.itertuples(index=False):
        i, j = ix.get(str(row.passer_id)), ix.get(str(row.receiver_id))
        if i is not None and j is not None and i != j:
            out[i, j] += float(row.passes)
    np.fill_diagonal(out, 0.0)
    return out


def _minute_vector(minutes: pd.DataFrame, games: set[str], ids: list[str]) -> np.ndarray:
    ix = {pid: i for i, pid in enumerate(ids)}
    result = np.zeros(len(ids), dtype=float)
    if not games:
        return result
    grouped = minutes[minutes.game_id.isin(games)].groupby("player_id", as_index=False).minutes.sum()
    for row in grouped.itertuples(index=False):
        i = ix.get(str(row.player_id))
        if i is not None:
            result[i] = float(row.minutes)
    return result


def _capped_minutes(base: np.ndarray, eligible: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Cap a 240-minute rotation at 48 per player, reallocating overflow."""
    base = np.asarray(base, dtype=float)
    eligible = np.asarray(eligible, dtype=bool)
    if not np.isclose(base.sum(), TEAM_MINUTES):
        raise ValueError("Scaled baseline minutes do not sum to 240.")
    forecast = np.minimum(base, PLAYER_MINUTES_CAP)
    remaining = TEAM_MINUTES - forecast.sum()
    while remaining > 1e-8:
        can_receive = eligible & (forecast < PLAYER_MINUTES_CAP - 1e-9)
        if not can_receive.any():
            raise ValueError("Minute cap leaves no eligible capacity to reach 240 minutes.")
        capacity = np.maximum(0.0, PLAYER_MINUTES_CAP - forecast)
        allocation_weights = np.asarray(weights, dtype=float) * can_receive
        if allocation_weights.sum() <= 0:
            allocation_weights = capacity * can_receive
        allocation_weights = _normalise(allocation_weights)
        proposed = remaining * allocation_weights
        add = np.minimum(proposed, capacity)
        add[~can_receive] = 0.0
        if add.sum() <= 0:
            raise ValueError("Unable to reallocate minute overflow under the 48-minute cap.")
        forecast += add
        remaining = TEAM_MINUTES - forecast.sum()
    return forecast


def estimate_minutes(
    ids: list[str], hub: int, present_minutes: np.ndarray,
    early_absent_minutes: np.ndarray, n_present: int, n_absent: int,
    positions: dict[str, set[str]],
) -> tuple[np.ndarray, dict[str, object]]:
    """Apply the documented 240-minute, position/depth, and early-gain method."""
    if present_minutes[hub] <= 0:
        raise ValueError("Selected hub has no minutes in hub-present training games.")
    total = present_minutes.sum()
    if total <= 0:
        raise ValueError("No minutes are available in hub-present training games.")
    raw_base = TEAM_MINUTES * present_minutes / total
    eligible = present_minutes > 0
    eligible[hub] = False
    if int(eligible.sum()) * int(PLAYER_MINUTES_CAP) < TEAM_MINUTES:
        raise ValueError("Fewer than five eligible nonhub players; cannot form a 240-minute rotation under the 48-minute cap.")

    hub_position = positions.get(ids[hub], set())
    position_fit = np.zeros(len(ids), dtype=float)
    depth_rank = np.ones(len(ids), dtype=float)
    same_position: list[int] = []
    for i, pid in enumerate(ids):
        if not eligible[i]:
            continue
        player_position = positions.get(pid, set())
        if hub_position and player_position:
            position_fit[i] = 1.0 if hub_position & player_position else 0.25
        else:
            position_fit[i] = 0.5
        if position_fit[i] == 1.0:
            same_position.append(i)
    for rank, i in enumerate(sorted(same_position, key=lambda k: (-raw_base[k], _stable_id_key(ids[k]))), start=1):
        depth_rank[i] = rank

    initial_capacity = np.maximum(0.0, PLAYER_MINUTES_CAP - raw_base)
    fallback = initial_capacity * position_fit / depth_rank
    fallback[~eligible] = 0.0
    fallback = _normalise(fallback, eligible.astype(float))

    # First enforce the team total and 48-minute cap on the scaled baseline.
    cap_eligible = present_minutes > 0
    base = _capped_minutes(raw_base, cap_eligible, fallback)
    hub_minutes = float(base[hub])
    base_nohub = base.copy()
    base_nohub[hub] = 0.0

    # Use observed positive per-game minute gains only inside the first-20 window.
    historical = np.zeros(len(ids), dtype=float)
    if n_absent > 0 and n_present > 0:
        present_per_game = present_minutes / n_present
        absent_per_game = early_absent_minutes / n_absent
        historical = np.maximum(0.0, absent_per_game - present_per_game)
        historical[~eligible] = 0.0
    if historical.sum() > 0:
        historical = _normalise(historical)
        alpha = n_absent / (n_absent + HISTORICAL_PRIOR_GAMES)
    else:
        alpha = 0.0
    weights = (1 - alpha) * fallback + alpha * historical
    weights[~eligible] = 0.0
    weights = _normalise(weights, fallback)

    forecast = base_nohub.copy()
    remaining = hub_minutes
    while remaining > 1e-8:
        can_receive = eligible & (forecast < PLAYER_MINUTES_CAP - 1e-9)
        if not can_receive.any():
            raise ValueError("No eligible minute capacity remains after removing the hub.")
        active_weights = weights * can_receive
        if active_weights.sum() <= 0:
            active_weights = np.maximum(0.0, PLAYER_MINUTES_CAP - forecast) * can_receive
        active_weights = _normalise(active_weights)
        proposed = remaining * active_weights
        add = np.minimum(proposed, np.maximum(0.0, PLAYER_MINUTES_CAP - forecast))
        add[~can_receive] = 0.0
        if add.sum() <= 0:
            raise ValueError("Unable to reallocate the hub’s minutes under the 48-minute cap.")
        forecast += add
        remaining = hub_minutes - float(add.sum()) if np.isclose(forecast.sum(), 240.0) else 240.0 - float(forecast.sum())

    if not np.isclose(forecast.sum(), TEAM_MINUTES) or forecast.max() > PLAYER_MINUTES_CAP + 1e-7:
        raise ValueError("Minute forecast failed the 240-minute total or 48-minute player cap.")
    if forecast[hub] != 0:
        raise ValueError("Hub minutes must be zero in the replacement rotation.")
    details = {
        "baseline_scaled_minutes": raw_base.tolist(),
        "capped_baseline_minutes": base.tolist(),
        "forecast_minutes": forecast.tolist(),
        "fallback_replacement_weights": fallback.tolist(),
        "early_absence_gain_weights": historical.tolist(),
        "early_absence_blend": float(alpha),
        "position_fit": position_fit.tolist(),
        "position_depth_rank": depth_rank.tolist(),
    }
    return forecast, details


def estimate_roles(
    P: np.ndarray, early_absent: np.ndarray,
    present_minutes: np.ndarray, absent_minutes: np.ndarray,
    forecast_minutes: np.ndarray, hub: int, n_absent: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """Estimate outgoing sender shares and incoming receiver shares separately."""
    n = len(present_minutes)
    eligible = (present_minutes > 0) & (forecast_minutes > 0)
    eligible[hub] = False
    sender_shares: list[np.ndarray] = []
    role_weights: dict[str, object] = {}

    for role, axis in (("sender", 1), ("receiver", 0)):
        counts = P.sum(axis=axis)
        absent_counts = early_absent.sum(axis=axis)
        peer_minutes = present_minutes[eligible].sum()
        if peer_minutes <= 0:
            raise ValueError(f"No eligible minutes to estimate {role} rates.")
        peer_rate = counts[eligible].sum() / peer_minutes
        present_rate = (counts + RATE_PRIOR_MINUTES * peer_rate) / (present_minutes + RATE_PRIOR_MINUTES)
        present_rate[~eligible] = 0.0
        base = _normalise(forecast_minutes * present_rate * eligible, forecast_minutes * eligible)

        absent_rate = (absent_counts + RATE_PRIOR_MINUTES * present_rate) / (absent_minutes + RATE_PRIOR_MINUTES)
        absent_rate[~eligible] = 0.0
        gains = forecast_minutes * np.maximum(absent_rate - present_rate, 0.0) * eligible
        if n_absent > 0 and gains.sum() > 0:
            gain_share = _normalise(gains)
            alpha = n_absent / (n_absent + HISTORICAL_PRIOR_GAMES)
        else:
            gain_share = base.copy()
            alpha = 0.0
        final = (1 - alpha) * base + alpha * gain_share
        final[~eligible] = 0.0
        final = _normalise(final, forecast_minutes * eligible)
        sender_shares.append(final)
        role_weights[role] = {
            "pooled_passes_per_minute": float(peer_rate),
            "shrunk_hub_present_rate": present_rate.tolist(),
            "shrunk_early_absent_rate": absent_rate.tolist(),
            "base_share": base.tolist(),
            "positive_gain_share": gain_share.tolist(),
            "blend": float(alpha),
            "final_share": final.tolist(),
        }
    return sender_shares[0], sender_shares[1], role_weights


def _route(shares: np.ndarray, exclude: int, hub: int, minute_fallback: np.ndarray) -> np.ndarray:
    result = shares.copy()
    result[exclude] = 0.0
    result[hub] = 0.0
    if result.sum() <= 0:
        result = minute_fallback.copy()
        result[exclude] = 0.0
        result[hub] = 0.0
    return _normalise(result)


def predict_network(P: np.ndarray, sender: np.ndarray, receiver: np.ndarray,
                    forecast_minutes: np.ndarray, hub: int) -> np.ndarray:
    """Keep teammate edges and redistribute hub edges with normalized shares."""
    D = P.copy()
    D[hub, :] = 0.0
    D[:, hub] = 0.0
    M = D.copy()
    for j in range(len(P)):
        if j != hub and P[hub, j] > 0:
            M[:, j] += P[hub, j] * _route(sender, j, hub, forecast_minutes)
    for i in range(len(P)):
        if i != hub and P[i, hub] > 0:
            M[i, :] += P[i, hub] * _route(receiver, i, hub, forecast_minutes)
    np.fill_diagonal(M, 0.0)
    if not np.isfinite(M).all() or (M < -1e-10).any():
        raise ValueError("Predicted network has nonfinite or negative edge weights.")
    if not np.isclose(M.sum(), P.sum(), rtol=1e-9, atol=1e-7):
        raise ValueError("Predicted network did not preserve the training pass total.")
    if M[hub, :].sum() != 0 or M[:, hub].sum() != 0:
        raise ValueError("Predicted network still contains a hub edge.")
    return M


def delete_hub_baseline(P: np.ndarray, hub: int) -> np.ndarray:
    baseline = P.copy()
    baseline[hub, :] = 0.0
    baseline[:, hub] = 0.0
    return baseline


def normalized_entropy(A: np.ndarray, n_ref: int) -> float:
    if n_ref <= 2 or A.sum() <= 0:
        return float("nan")
    row_totals = A.sum(axis=1)
    total = float(A.sum())
    entropies = np.zeros(len(A), dtype=float)
    for i, outgoing in enumerate(row_totals):
        if outgoing <= 0:
            continue
        p = A[i, :] / outgoing
        positive = p > 0
        entropies[i] = -float(np.sum(p[positive] * np.log2(p[positive])))
    team_entropy = float(np.sum((row_totals / total) * entropies))
    return team_entropy / math.log2(n_ref - 1)


def connection_error(M: np.ndarray, A: np.ndarray) -> float:
    if M.sum() <= 0 or A.sum() <= 0:
        return float("nan")
    return 0.5 * float(np.abs(M / M.sum() - A / A.sum()).sum())


def _draw_four_networks(P: np.ndarray, M: np.ndarray, A: np.ndarray, D: np.ndarray,
                        ids: list[str], names: dict[str, str], hub: int, output: Path,
                        title: str) -> None:
    matrices = [P, M, A, D]
    labels = ["Early hub-present", "Predicted", "Actual hub-absent", "Delete-hub baseline"]
    active_union = [i for i in range(len(ids)) if any(mat[i].sum() + mat[:, i].sum() > 0 for mat in matrices)]
    if not active_union:
        return
    graph_ids = [ids[i] for i in active_union]
    graph_names = {pid: names.get(pid, pid) for pid in graph_ids}
    pos = nx.circular_layout(graph_ids)
    max_edge = max((float(mat.max()) for mat in matrices), default=0.0)
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))
    for ax, mat, label in zip(axes.flat, matrices, labels):
        G = nx.DiGraph()
        for i in active_union:
            G.add_node(ids[i])
        for i in active_union:
            for j in active_union:
                if i != j and mat[i, j] > 0:
                    G.add_edge(ids[i], ids[j], weight=float(mat[i, j]))
        volumes = {ids[i]: float(mat[i].sum() + mat[:, i].sum()) for i in active_union}
        max_volume = max(volumes.values(), default=1.0) or 1.0
        node_sizes = [300 + 1100 * volumes[x] / max_volume for x in graph_ids]
        node_colors = ["#f28e2b" if x == ids[hub] else "#4e79a7" for x in graph_ids]
        widths = [0.5 + 5.0 * G[u][v]["weight"] / max_edge for u, v in G.edges] if max_edge > 0 else []
        nx.draw_networkx_nodes(G, pos, nodelist=graph_ids, node_size=node_sizes,
                               node_color=node_colors, edgecolors="#1f2937", linewidths=0.8, ax=ax)
        nx.draw_networkx_labels(G, pos, labels=graph_names, font_size=7, ax=ax)
        if G.number_of_edges():
            nx.draw_networkx_edges(G, pos, edgelist=list(G.edges), width=widths,
                                   alpha=0.48, arrows=True, arrowsize=9,
                                   connectionstyle="arc3,rad=0.10", ax=ax)
        ax.set_title(label, fontsize=12)
        ax.axis("off")
    fig.suptitle(title, fontsize=15)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(output, dpi=180, bbox_inches="tight")
    plt.close(fig)


def _load_inputs(args: argparse.Namespace) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    passes = pd.read_csv(args.passes_csv, dtype={"season": str, "team_id": str, "game_id": str,
                                                 "passer_id": str, "receiver_id": str})
    minutes = pd.read_csv(args.minutes_csv, dtype={"season": str, "team_id": str, "game_id": str,
                                                   "player_id": str})
    players = pd.read_csv(args.players_csv, dtype={"player_id": str}) if args.players_csv else pd.DataFrame(columns=["player_id", "name", "position"])
    _require_columns(passes, {"season", "team_id", "game_id", "game_date", "game_type",
                              "passer_id", "receiver_id", "passes"}, "passes CSV")
    _require_columns(minutes, {"season", "team_id", "game_id", "game_date", "game_type",
                               "player_id", "minutes"}, "minutes CSV")
    if not players.empty:
        _require_columns(players, {"player_id"}, "players CSV")
    for frame, label in ((passes, "passes"), (minutes, "minutes")):
        frame["game_id"] = frame.game_id.astype(str)
        frame["game_date"] = pd.to_datetime(frame.game_date, errors="raise")
        frame["game_type"] = frame.game_type.astype(str).str.lower().str.replace(" ", "_", regex=False)
        if (frame["game_type"].isin({"regular", "regularseason", "regular-season"})).any():
            frame.loc[frame.game_type.isin({"regular", "regularseason", "regular-season"}), "game_type"] = "regular_season"
    passes["passes"] = pd.to_numeric(passes.passes, errors="raise").astype(float)
    minutes["minutes"] = pd.to_numeric(minutes.minutes, errors="raise").astype(float)
    if (passes.passes < 0).any() or (minutes.minutes < 0).any():
        raise ValueError("Pass counts and minutes must be nonnegative.")
    passes = passes[passes.passer_id != passes.receiver_id].copy()
    if not players.empty:
        players = players.drop_duplicates("player_id", keep="last")
    return passes, minutes, players


def _make_case(
    season: str, team_id: str, case_name: str,
    passes: pd.DataFrame, minutes: pd.DataFrame, players: pd.DataFrame,
    train_games: list[str], eval_games: list[str],
    out_root: Path, min_present_games: int, min_absent_games: int,
    hub_id_override: str | None = None,
) -> dict[str, object]:
    passes = passes[(passes.season.astype(str) == str(season)) & (passes.team_id.astype(str) == str(team_id))]
    minutes = minutes[(minutes.season.astype(str) == str(season)) & (minutes.team_id.astype(str) == str(team_id))]
    if not train_games or not eval_games:
        return {"season": season, "team_id": team_id, "case": case_name,
                "included": False, "reason": "missing_training_or_evaluation_games"}
    first20_passes = passes[(passes.game_id.isin(set(train_games))) & (passes.passes > 0)]
    first20_minutes = minutes[minutes.game_id.isin(set(train_games))]
    # The hub is selected only from the training-period passing network.
    first_ids = sorted(set(first20_passes.passer_id.astype(str)) | set(first20_passes.receiver_id.astype(str)), key=_stable_id_key)
    if not first_ids:
        return {"season": season, "team_id": team_id, "case": case_name, "included": False, "reason": "no_training_pass_edges"}
    first_ix = {pid: i for i, pid in enumerate(first_ids)}
    first_mat = _matrix(first20_passes, set(train_games), first_ids)
    if hub_id_override:
        if hub_id_override not in first_ix:
            raise ValueError(f"Hub {hub_id_override} is not present in training passing network for {season}/{team_id}/{case_name}.")
        hub_id = hub_id_override
    else:
        involvement = first_mat.sum(axis=0) + first_mat.sum(axis=1)
        hub_id = min((first_ids[i] for i in range(len(first_ids)) if involvement[i] == involvement.max()), key=_stable_id_key)
    # Player presence is explicit when supplied; otherwise positive minutes means appeared.
    if "appeared" in first20_minutes.columns:
        app = first20_minutes.copy()
        app["appeared"] = [_appeared_value(v, m) for v, m in zip(app["appeared"], app["minutes"])]
        app_by_game = app.groupby("game_id").apply(lambda x: bool((x.loc[x.player_id.astype(str) == hub_id, "appeared"]).any()), include_groups=False)
    else:
        app_by_game = first20_minutes.groupby("game_id").apply(lambda x: bool((x.loc[x.player_id.astype(str) == hub_id, "minutes"] > 0).any()), include_groups=False)
    present_games = [g for g in train_games if bool(app_by_game.get(g, False))]
    early_absent_games = [g for g in train_games if g not in present_games]
    eval_minutes = minutes[minutes.game_id.isin(set(eval_games))]
    if "appeared" in eval_minutes.columns:
        app = eval_minutes.copy()
        app["appeared"] = [_appeared_value(v, m) for v, m in zip(app["appeared"], app["minutes"])]
        absent_game_ids = set(g for g in eval_games if not bool((app.loc[(app.game_id == g) & (app.player_id.astype(str) == hub_id), "appeared"]).any()))
    else:
        present_later = set(eval_minutes.loc[(eval_minutes.player_id.astype(str) == hub_id) & (eval_minutes.minutes > 0), "game_id"].astype(str))
        absent_game_ids = set(eval_games) - present_later
    later_absent_games = [g for g in eval_games if g in absent_game_ids]
    if len(present_games) < min_present_games:
        return {"season": season, "team_id": team_id, "case": case_name, "hub_id": hub_id,
                "hub_present_training_games": len(present_games), "later_hub_absent_games": len(later_absent_games),
                "included": False, "reason": "below_hub_present_threshold"}
    if len(later_absent_games) < min_absent_games:
        return {"season": season, "team_id": team_id, "case": case_name, "hub_id": hub_id,
                "hub_present_training_games": len(present_games), "later_hub_absent_games": len(later_absent_games),
                "included": False, "reason": "below_later_absence_threshold"}

    # Include future-only IDs only to align/score the held-out actual matrix.
    actual_edges = passes[passes.game_id.isin(set(later_absent_games))]
    ids = sorted(set(first_ids) | set(actual_edges.passer_id.astype(str)) | set(actual_edges.receiver_id.astype(str)), key=_stable_id_key)
    hub = ids.index(hub_id)
    positions: dict[str, set[str]] = {}
    names: dict[str, str] = {}
    if not players.empty:
        for row in players.itertuples(index=False):
            pid = str(row.player_id)
            if hasattr(row, "position"):
                positions[pid] = _position_set(row.position)
            if hasattr(row, "name") and pd.notna(row.name):
                names[pid] = str(row.name)
    P = _matrix(passes, set(present_games), ids)
    early_absent_P = _matrix(passes, set(early_absent_games), ids)
    A = _matrix(passes, set(later_absent_games), ids)
    present_minutes = _minute_vector(minutes, set(present_games), ids)
    early_absent_minutes = _minute_vector(minutes, set(early_absent_games), ids)
    forecast_minutes, minute_details = estimate_minutes(
        ids, hub, present_minutes, early_absent_minutes,
        len(present_games), len(early_absent_games), positions,
    )
    sender, receiver, role_details = estimate_roles(
        P, early_absent_P, present_minutes, early_absent_minutes,
        forecast_minutes, hub, len(early_absent_games),
    )
    M = predict_network(P, sender, receiver, forecast_minutes, hub)
    D = delete_hub_baseline(P, hub)
    active_union = (P.sum(axis=0) + P.sum(axis=1) + A.sum(axis=0) + A.sum(axis=1)) > 0
    n_ref = int(active_union.sum())
    entropies = {k: normalized_entropy(v, n_ref) for k, v in {"training": P, "prediction": M, "actual": A, "baseline": D}.items()}
    entropy_model = abs(entropies["prediction"] - entropies["actual"]) if np.isfinite(entropies["prediction"]) and np.isfinite(entropies["actual"]) else float("nan")
    entropy_base = abs(entropies["baseline"] - entropies["actual"]) if np.isfinite(entropies["baseline"]) and np.isfinite(entropies["actual"]) else float("nan")
    conn_model, conn_base = connection_error(M, A), connection_error(D, A)

    safe_case = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(case_name))
    case_dir = out_root / str(season) / str(team_id) / safe_case
    case_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(P, index=ids, columns=ids).to_csv(case_dir / "early_hub_present.csv", index_label="player_id")
    pd.DataFrame(M, index=ids, columns=ids).to_csv(case_dir / "predicted_network.csv", index_label="player_id")
    pd.DataFrame(A, index=ids, columns=ids).to_csv(case_dir / "actual_hub_absent.csv", index_label="player_id")
    pd.DataFrame(D, index=ids, columns=ids).to_csv(case_dir / "delete_hub_baseline.csv", index_label="player_id")
    pd.DataFrame({"player_id": ids, "name": [names.get(pid, pid) for pid in ids],
                  "forecast_minutes": forecast_minutes, "sender_share": sender,
                  "receiver_share": receiver}).to_csv(case_dir / "replacement_roles.csv", index=False)
    _draw_four_networks(P, M, A, D, ids, names, hub, case_dir / "four_networks.png",
                        f"{season} {team_id} {case_name} — hub {names.get(hub_id, hub_id)}")
    detail = {
        "season": season, "team_id": team_id, "case": case_name, "hub_id": hub_id,
        "hub_name": names.get(hub_id, hub_id), "training_game_ids": train_games,
        "early_hub_present_game_ids": present_games, "early_hub_absent_game_ids": early_absent_games,
        "evaluation_absent_game_ids": later_absent_games,
        "N_ref": n_ref, "entropy": entropies,
        "entropy_error_model": entropy_model, "entropy_error_delete_hub": entropy_base,
        "connection_error_model": conn_model, "connection_error_delete_hub": conn_base,
        "minute_method": minute_details, "passing_role_method": role_details,
        "forecast_total_minutes": float(forecast_minutes.sum()),
        "forecast_max_player_minutes": float(forecast_minutes.max()),
        "early_training_pass_total": float(P.sum()), "predicted_pass_total": float(M.sum()),
        "actual_pass_total": float(A.sum()),
    }
    (case_dir / "method_details.json").write_text(json.dumps(detail, indent=2, ensure_ascii=False))
    return {"season": season, "team_id": team_id, "case": case_name, "hub_id": hub_id,
            "hub_name": names.get(hub_id, hub_id), "hub_present_training_games": len(present_games),
            "early_hub_absent_games": len(early_absent_games), "later_hub_absent_games": len(later_absent_games),
            "included": True, "reason": "", "N_ref": n_ref,
            "entropy_error_model": entropy_model, "entropy_error_delete_hub": entropy_base,
            "connection_error_model": conn_model, "connection_error_delete_hub": conn_base,
            "forecast_total_minutes": float(forecast_minutes.sum()),
            "forecast_max_player_minutes": float(forecast_minutes.max()),
            "output_directory": str(case_dir)}


def _regular_season_cases(passes: pd.DataFrame, minutes: pd.DataFrame,
                          season: str | None, team: str | None) -> list[tuple[str, str, str, list[str], list[str], str | None]]:
    p = passes[passes.game_type == "regular_season"]
    m = minutes[minutes.game_type == "regular_season"]
    if season:
        p, m = p[p.season == season], m[m.season == season]
    if team:
        p, m = p[p.team_id == team], m[m.team_id == team]
    cases = []
    pairs = sorted(set(zip(p.season.astype(str), p.team_id.astype(str))) | set(zip(m.season.astype(str), m.team_id.astype(str))))
    for season_id, team_id in pairs:
        pm = p[(p.season == season_id) & (p.team_id == team_id)]
        mm = m[(m.season == season_id) & (m.team_id == team_id)]
        meta = pd.concat([pm[["game_id", "game_date"]], mm[["game_id", "game_date"]]]).drop_duplicates("game_id").sort_values(["game_date", "game_id"])
        ordered = meta.game_id.astype(str).tolist()
        if len(ordered) < 20:
            cases.append((season_id, team_id, "regular_season", ordered, [], None))
            continue
        cases.append((season_id, team_id, "regular_season", ordered[:20], ordered[20:], None))
    return cases


def _playoff_cases(path: str) -> list[tuple[str, str, str, list[str], list[str], str | None]]:
    cases = pd.read_csv(path, dtype=str).fillna("")
    _require_columns(cases, {"season", "team_id", "case", "training_game_ids", "absence_game_ids"}, "playoff cases CSV")
    result = []
    for row in cases.itertuples(index=False):
        train = [x.strip() for x in row.training_game_ids.split(";") if x.strip()]
        absent = [x.strip() for x in row.absence_game_ids.split(";") if x.strip()]
        hub = str(getattr(row, "hub_id", "")).strip() or None
        result.append((str(row.season), str(row.team_id), str(row.case), train, absent, hub))
    return result


def _nba_payload(endpoint_class, parameters: dict[str, object], cache_dir: Path,
                 request_delay: float) -> dict:
    """Fetch one nba_api response, caching successful raw JSON by endpoint and parameters."""
    global _LAST_NBA_REQUEST
    signature = json.dumps({"endpoint": endpoint_class.__name__, "parameters": parameters},
                           sort_keys=True, default=str)
    key = hashlib.sha256(signature.encode("utf-8")).hexdigest()
    cache_file = cache_dir / f"{endpoint_class.__name__}_{key}.json"
    if cache_file.exists():
        payload = json.loads(cache_file.read_text())
        _result_frame(payload, _endpoint_result_name(endpoint_class.__name__))
        return payload
    cache_dir.mkdir(parents=True, exist_ok=True)
    last_error = None
    for attempt in range(4):
        wait = request_delay - (time.monotonic() - _LAST_NBA_REQUEST)
        if wait > 0:
            time.sleep(wait)
        _LAST_NBA_REQUEST = time.monotonic()
        try:
            response = endpoint_class(**parameters)
            payload = response.get_dict()
            _result_frame(payload, _endpoint_result_name(endpoint_class.__name__))
            cache_file.write_text(json.dumps(payload, separators=(",", ":"), default=str))
            return payload
        except Exception as exc:  # retry network/API failures; invalid data remains uncached
            last_error = exc
            if attempt < 3:
                time.sleep(min(8.0, 1.5 ** (attempt + 1)))
    raise RuntimeError(f"NBA Stats request failed for {endpoint_class.__name__} {parameters}: {last_error}")


def _endpoint_result_name(endpoint_name: str) -> str:
    return {
        "PlayerGameLogs": "PlayerGameLogs",
        "CommonTeamRoster": "CommonTeamRoster",
        "PlayerDashPtPass": "PassesMade",
        "LeagueDashPtStats": "LeagueDashPtStats",
    }[endpoint_name]


def _result_frame(payload: dict, name: str) -> pd.DataFrame:
    """Read a named result set, checking its headers and row lengths."""
    sets = payload.get("resultSets", payload.get("resultSet"))
    if isinstance(sets, dict):
        sets = [sets]
    if not isinstance(sets, list):
        raise ValueError("NBA response has no result-set list.")
    table = next((x for x in sets if isinstance(x, dict) and x.get("name") == name), None)
    if table is None:
        raise ValueError(f"NBA response is missing result set {name}.")
    columns, rows = table.get("headers"), table.get("rowSet")
    if not isinstance(columns, list) or not isinstance(rows, list):
        raise ValueError(f"Malformed NBA result set {name}.")
    if len(columns) != len(set(columns)) or any(not isinstance(row, list) or len(row) != len(columns) for row in rows):
        raise ValueError(f"Malformed rows or duplicate columns in NBA result set {name}.")
    return pd.DataFrame(rows, columns=columns)


def _parse_minutes(value: object) -> float:
    if pd.isna(value):
        return 0.0
    if isinstance(value, (int, float, np.number)):
        return float(value)
    value = str(value).strip()
    if not value:
        return 0.0
    if ":" in value:
        minutes, seconds = value.split(":", 1)
        return float(minutes) + float(seconds) / 60.0
    return float(value)


def _fetch_player_game_logs(season: str, season_type: str, cache_dir: Path,
                            request_delay: float) -> pd.DataFrame:
    from nba_api.stats.endpoints import playergamelogs
    params = {"season_nullable": season, "season_type_nullable": season_type,
              "league_id_nullable": "00"}
    payload = _nba_payload(playergamelogs.PlayerGameLogs, params, cache_dir, request_delay)
    frame = _result_frame(payload, "PlayerGameLogs")
    required = {"PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE", "MIN"}
    if not required.issubset(frame.columns):
        raise ValueError(f"PlayerGameLogs missing columns: {sorted(required - set(frame.columns))}")
    frame = frame[list(required)].copy()
    frame["GAME_ID"] = frame.GAME_ID.astype(str).str.zfill(10)
    frame["PLAYER_ID"] = frame.PLAYER_ID.astype(int).astype(str)
    frame["TEAM_ID"] = frame.TEAM_ID.astype(int).astype(str)
    frame["GAME_DATE"] = pd.to_datetime(frame.GAME_DATE, errors="raise")
    frame["MIN"] = frame.MIN.map(_parse_minutes)
    if frame.duplicated(["TEAM_ID", "GAME_ID", "PLAYER_ID"]).any():
        raise ValueError("PlayerGameLogs contains duplicate team/player/game rows.")
    if (frame.MIN < 0).any() or not np.isfinite(frame.MIN).all():
        raise ValueError("PlayerGameLogs has invalid minutes.")
    return frame


def _fetch_positions(season: str, teams: list[dict], cache_dir: Path,
                     request_delay: float) -> tuple[dict[str, set[str]], dict[str, str]]:
    from nba_api.stats.endpoints import commonteamroster
    positions: dict[str, set[str]] = {}
    names: dict[str, str] = {}
    for team in teams:
        params = {"team_id": int(team["id"]), "season": season}
        payload = _nba_payload(commonteamroster.CommonTeamRoster, params, cache_dir, request_delay)
        frame = _result_frame(payload, "CommonTeamRoster")
        required = {"PLAYER_ID", "PLAYER", "POSITION", "TeamID"}
        if not required.issubset(frame.columns):
            raise ValueError(f"CommonTeamRoster missing columns: {sorted(required - set(frame.columns))}")
        if len(frame) and not pd.to_numeric(frame.TeamID).eq(int(team["id"])).all():
            raise ValueError(f"Roster response does not match team {team['abbreviation']}.")
        for row in frame.itertuples(index=False):
            pid = str(int(getattr(row, "PLAYER_ID")))
            positions.setdefault(pid, set()).update(_position_set(getattr(row, "POSITION")))
            names[pid] = str(getattr(row, "PLAYER"))
    return positions, names


def _consecutive_game_groups(selected: list[str], schedule: list[str]) -> list[list[str]]:
    wanted = set(map(str, selected))
    result: list[list[str]] = []
    current: list[str] = []
    for game_id in schedule:
        if game_id in wanted:
            current.append(game_id)
        elif current:
            result.append(current)
            current = []
    if current:
        result.append(current)
    return result


def _fetch_daily_passing(season: str, season_type: str, date: pd.Timestamp,
                         cache_dir: Path, request_delay: float) -> pd.DataFrame:
    from nba_api.stats.endpoints import leaguedashptstats
    day = date.strftime("%m/%d/%Y")
    params = {"season": season, "season_type_all_star": season_type,
              "player_or_team": "Player", "per_mode_simple": "Totals",
              "pt_measure_type": "Passing", "date_from_nullable": day,
              "date_to_nullable": day}
    payload = _nba_payload(leaguedashptstats.LeagueDashPtStats, params, cache_dir, request_delay)
    frame = _result_frame(payload, "LeagueDashPtStats")
    required = {"PLAYER_ID", "TEAM_ID", "GP", "PASSES_MADE", "PASSES_RECEIVED"}
    if not required.issubset(frame.columns):
        raise ValueError(f"Daily passing response missing columns: {sorted(required - set(frame.columns))}")
    for column in required:
        frame[column] = pd.to_numeric(frame[column], errors="raise")
    return frame


def _profile_edges(season: str, season_type: str, team_id: int, player_id: int,
                   player_games: pd.DataFrame, cache_dir: Path, request_delay: float,
                   daily_cache: dict[tuple[str, str, str], pd.DataFrame]) -> pd.DataFrame:
    from nba_api.stats.endpoints import playerdashptpass
    start = player_games.GAME_DATE.min().strftime("%m/%d/%Y")
    end = player_games.GAME_DATE.max().strftime("%m/%d/%Y")
    params = {"player_id": int(player_id), "team_id": int(team_id),
              "season": season, "season_type_all_star": season_type,
              "per_mode_simple": "Totals", "date_from_nullable": start,
              "date_to_nullable": end}
    payload = _nba_payload(playerdashptpass.PlayerDashPtPass, params, cache_dir, request_delay)
    frame = _result_frame(payload, "PassesMade")
    required = {"PLAYER_ID", "TEAM_ID", "PASS_TEAMMATE_PLAYER_ID", "PASS"}
    if not required.issubset(frame.columns):
        raise ValueError(f"PlayerDashPtPass missing columns: {sorted(required - set(frame.columns))}")
    if len(frame):
        frame = frame.copy()
        for column in required:
            frame[column] = pd.to_numeric(frame[column], errors="raise")
        if not frame.PLAYER_ID.eq(int(player_id)).all() or not frame.TEAM_ID.eq(int(team_id)).all():
            raise ValueError("PlayerDashPtPass response contains a different passer or team.")
        if (frame.PASS < 0).any() or (frame.PASS != np.floor(frame.PASS)).any():
            raise ValueError("Passing endpoint returned invalid pass counts.")
        return frame[["PASS_TEAMMATE_PLAYER_ID", "PASS"]].rename(
            columns={"PASS_TEAMMATE_PLAYER_ID": "receiver_id", "PASS": "passes"})

    # Never assume that an empty profile is zero. Confirm an explicit daily zero
    # for every official appearance within this query window.
    for row in player_games[["GAME_DATE", "GAME_ID"]].drop_duplicates().itertuples(index=False):
        key = (season, season_type, row.GAME_DATE.strftime("%Y-%m-%d"))
        if key not in daily_cache:
            daily_cache[key] = _fetch_daily_passing(season, season_type, row.GAME_DATE,
                                                    cache_dir, request_delay)
        daily = daily_cache[key]
        player_rows = daily[daily.PLAYER_ID.eq(int(player_id))]
        if len(player_rows) != 1 or not player_rows.GP.eq(1).all() or not player_rows.PASSES_MADE.eq(0).all():
            raise ValueError(f"Empty outgoing-pass profile for player {player_id} is not independently verified as zero on {row.GAME_DATE.date()}.")
    return pd.DataFrame(columns=["receiver_id", "passes"])


def _window_matrix(season: str, season_type: str, team_id: int,
                   game_ids: list[str], team_logs: pd.DataFrame, ids: list[str],
                   cache_dir: Path, request_delay: float,
                   daily_cache: dict[tuple[str, str, str], pd.DataFrame]) -> np.ndarray:
    result = np.zeros((len(ids), len(ids)), dtype=float)
    if not game_ids:
        return result
    selected = team_logs[team_logs.GAME_ID.isin(set(game_ids))]
    if selected.empty:
        raise ValueError(f"No player-game rows found for selected games: {game_ids}")
    ix = {pid: i for i, pid in enumerate(ids)}
    for player_id, player_games in selected.groupby("PLAYER_ID"):
        edges = _profile_edges(season, season_type, team_id, int(player_id),
                               player_games, cache_dir, request_delay, daily_cache)
        i = ix[str(player_id)]
        for row in edges.itertuples(index=False):
            receiver = str(int(row.receiver_id))
            if receiver not in ix:
                raise ValueError(f"Pass recipient {receiver} is not in the season player log for team {team_id}.")
            j = ix[receiver]
            if i != j:
                result[i, j] += float(row.passes)
    np.fill_diagonal(result, 0.0)
    return result


def _sum_game_groups(season: str, season_type: str, team_id: int,
                     selected_games: list[str], schedule: list[str],
                     team_logs: pd.DataFrame, ids: list[str], cache_dir: Path,
                     request_delay: float,
                     daily_cache: dict[tuple[str, str, str], pd.DataFrame]) -> np.ndarray:
    result = np.zeros((len(ids), len(ids)), dtype=float)
    for group in _consecutive_game_groups(selected_games, schedule):
        result += _window_matrix(season, season_type, team_id, group, team_logs,
                                 ids, cache_dir, request_delay, daily_cache)
    return result


def _save_mined_case(season: str, team_abbr: str, case_name: str,
                     hub_id: str, ids: list[str], P: np.ndarray, E: np.ndarray,
                     A: np.ndarray, present_minutes: np.ndarray,
                     early_absent_minutes: np.ndarray, n_present: int,
                     n_early_absent: int, train_ids: list[str], absent_ids: list[str],
                     positions: dict[str, set[str]], names: dict[str, str],
                     out_root: Path) -> dict[str, object]:
    hub = ids.index(hub_id)
    forecast_minutes, minute_details = estimate_minutes(
        ids, hub, present_minutes, early_absent_minutes, n_present,
        n_early_absent, positions)
    sender, receiver, role_details = estimate_roles(
        P, E, present_minutes, early_absent_minutes, forecast_minutes,
        hub, n_early_absent)
    M = predict_network(P, sender, receiver, forecast_minutes, hub)
    D = delete_hub_baseline(P, hub)
    n_ref = int(((P.sum(axis=0) + P.sum(axis=1) + A.sum(axis=0) + A.sum(axis=1)) > 0).sum())
    entropy = {k: normalized_entropy(v, n_ref) for k, v in
               {"training": P, "prediction": M, "actual": A, "baseline": D}.items()}
    ee_model = abs(entropy["prediction"] - entropy["actual"])
    ee_base = abs(entropy["baseline"] - entropy["actual"])
    ce_model, ce_base = connection_error(M, A), connection_error(D, A)
    safe_case = re.sub(r"[^A-Za-z0-9_.-]+", "_", case_name)
    case_dir = out_root / str(season) / team_abbr / safe_case
    case_dir.mkdir(parents=True, exist_ok=True)
    for filename, matrix in (("early_hub_present.csv", P), ("predicted_network.csv", M),
                             ("actual_hub_absent.csv", A), ("delete_hub_baseline.csv", D)):
        pd.DataFrame(matrix, index=ids, columns=ids).to_csv(case_dir / filename, index_label="player_id")
    pd.DataFrame({"player_id": ids, "name": [names.get(pid, pid) for pid in ids],
                  "forecast_minutes": forecast_minutes, "sender_share": sender,
                  "receiver_share": receiver}).to_csv(case_dir / "replacement_roles.csv", index=False)
    _draw_four_networks(P, M, A, D, ids, names, hub, case_dir / "four_networks.png",
                        f"{season} {team_abbr} {case_name} — hub {names.get(hub_id, hub_id)}")
    details = {"season": season, "team": team_abbr, "case": case_name,
               "hub_id": hub_id, "hub_name": names.get(hub_id, hub_id),
               "training_game_ids": train_ids, "absence_game_ids": absent_ids,
               "N_ref": n_ref, "entropy": entropy,
               "entropy_error_model": ee_model, "entropy_error_delete_hub": ee_base,
               "connection_error_model": ce_model, "connection_error_delete_hub": ce_base,
               "minute_method": minute_details, "passing_role_method": role_details,
               "forecast_total_minutes": float(forecast_minutes.sum()),
               "forecast_max_player_minutes": float(forecast_minutes.max()),
               "training_pass_total": float(P.sum()), "prediction_pass_total": float(M.sum()),
               "actual_pass_total": float(A.sum())}
    (case_dir / "method_details.json").write_text(json.dumps(details, indent=2, ensure_ascii=False))
    return {"season": season, "team_id": team_abbr, "case": case_name, "hub_id": hub_id,
            "hub_name": names.get(hub_id, hub_id), "included": True, "reason": "",
            "hub_present_training_games": n_present, "early_hub_absent_games": n_early_absent,
            "later_hub_absent_games": len(absent_ids), "N_ref": n_ref,
            "entropy_error_model": ee_model, "entropy_error_delete_hub": ee_base,
            "connection_error_model": ce_model, "connection_error_delete_hub": ce_base,
            "output_directory": str(case_dir)}


def _run_api_case(season: str, season_type: str, team_id: int, team_abbr: str,
                  case_name: str, train_ids: list[str], eval_candidates: list[str],
                  logs: pd.DataFrame, positions: dict[str, set[str]], names: dict[str, str],
                  cache_dir: Path, out_root: Path, request_delay: float,
                  min_present: int, min_absent: int,
                  hub_override: str | None = None) -> dict[str, object]:
    team_logs = logs[logs.TEAM_ID.astype(str).eq(str(team_id))].copy()
    team_logs["GAME_ID"] = team_logs.GAME_ID.astype(str)
    schedule_frame = team_logs[["GAME_ID", "GAME_DATE"]].drop_duplicates("GAME_ID").sort_values(["GAME_DATE", "GAME_ID"])
    schedule = schedule_frame.GAME_ID.tolist()
    if not train_ids or not eval_candidates or not set(train_ids + eval_candidates).issubset(set(schedule)):
        return {"season": season, "team_id": team_abbr, "case": case_name,
                "included": False, "reason": "missing_training_or_evaluation_games"}
    train_ids = [gid for gid in schedule if gid in set(train_ids)]
    eval_candidates = [gid for gid in schedule if gid in set(eval_candidates)]
    ids = sorted(set(team_logs.loc[team_logs.GAME_ID.isin(set(train_ids + eval_candidates)), "PLAYER_ID"].astype(str)), key=_stable_id_key)
    if not ids:
        return {"season": season, "team_id": team_abbr, "case": case_name, "included": False, "reason": "no_players_in_case"}
    daily_cache: dict[tuple[str, str, str], pd.DataFrame] = {}
    all_training = _sum_game_groups(season, season_type, team_id, train_ids, schedule,
                                    team_logs, ids, cache_dir, request_delay, daily_cache)
    involvement = all_training.sum(axis=0) + all_training.sum(axis=1)
    if involvement.max() <= 0:
        return {"season": season, "team_id": team_abbr, "case": case_name,
                "included": False, "reason": "no_verified_training_pass_edges"}
    if hub_override:
        if hub_override not in ids:
            raise ValueError(f"Hub override {hub_override} not found in training player IDs.")
        hub_id = hub_override
    else:
        hub_id = min((ids[i] for i, value in enumerate(involvement) if value == involvement.max()), key=_stable_id_key)
    hub_games = set(team_logs.loc[team_logs.PLAYER_ID.astype(str).eq(hub_id), "GAME_ID"].astype(str))
    present_games = [gid for gid in train_ids if gid in hub_games]
    early_absent_games = [gid for gid in train_ids if gid not in hub_games]
    later_absent_games = [gid for gid in eval_candidates if gid not in hub_games]
    if len(present_games) < min_present:
        return {"season": season, "team_id": team_abbr, "case": case_name, "hub_id": hub_id,
                "hub_present_training_games": len(present_games), "later_hub_absent_games": len(later_absent_games),
                "included": False, "reason": "below_hub_present_threshold"}
    if len(later_absent_games) < min_absent:
        return {"season": season, "team_id": team_abbr, "case": case_name, "hub_id": hub_id,
                "hub_present_training_games": len(present_games), "later_hub_absent_games": len(later_absent_games),
                "included": False, "reason": "below_later_absence_threshold"}
    E = _sum_game_groups(season, season_type, team_id, early_absent_games, schedule,
                         team_logs, ids, cache_dir, request_delay, daily_cache)
    P = all_training - E
    if (P < -1e-8).any():
        raise ValueError("Early absence passes exceed the all-training window; API window aggregation is inconsistent.")
    P = np.maximum(P, 0.0)
    A = _sum_game_groups(season, season_type, team_id, later_absent_games, schedule,
                         team_logs, ids, cache_dir, request_delay, daily_cache)
    present_minutes = _minute_vector_from_api_logs(team_logs, present_games, ids)
    early_absent_minutes = _minute_vector_from_api_logs(team_logs, early_absent_games, ids)
    return _save_mined_case(season, team_abbr, case_name, hub_id, ids, P, E, A,
                            present_minutes, early_absent_minutes, len(present_games),
                            len(early_absent_games), train_ids, later_absent_games,
                            positions, names, out_root)


def _minute_vector_from_api_logs(logs: pd.DataFrame, game_ids: list[str], ids: list[str]) -> np.ndarray:
    ix = {pid: i for i, pid in enumerate(ids)}
    result = np.zeros(len(ids), dtype=float)
    selected = logs[logs.GAME_ID.isin(set(game_ids))].groupby("PLAYER_ID").MIN.sum()
    for pid, minutes in selected.items():
        if str(pid) in ix:
            result[ix[str(pid)]] = float(minutes)
    return result


def mine_and_run(args: argparse.Namespace) -> None:
    """Mine schedules, minutes, positions, and directed passing profiles from NBA Stats."""
    from nba_api.stats.static import teams as nba_teams
    requested_seasons = [value.strip() for value in args.mine_seasons.split(",") if value.strip()]
    if not requested_seasons:
        raise SystemExit("--mine-seasons needs one or more seasons such as 2024-25,2023-24.")
    root = Path(args.output_dir)
    api_cache = Path(args.cache_dir) if args.cache_dir else root / "nba_api_cache"
    raw_cache = api_cache / "raw"
    positions_cache = api_cache / "positions"
    records = []
    team_list = nba_teams.get_teams()
    for season in requested_seasons:
        print(f"Fetching NBA game logs and roster positions for {season}…", flush=True)
        logs = _fetch_player_game_logs(season, "Regular Season", raw_cache, args.api_delay)
        logs.to_csv(api_cache / f"player_game_logs_{season}_regular.csv", index=False)
        positions, names = _fetch_positions(season, team_list, positions_cache, args.api_delay)
        for team in team_list:
            team_id = int(team["id"])
            abbreviation = team["abbreviation"]
            if args.team and args.team not in {abbreviation, str(team_id)}:
                continue
            team_logs = logs[logs.TEAM_ID.astype(str).eq(str(team_id))]
            schedule = team_logs[["GAME_ID", "GAME_DATE"]].drop_duplicates("GAME_ID").sort_values(["GAME_DATE", "GAME_ID"])
            schedule_ids = schedule.GAME_ID.tolist()
            if len(schedule_ids) < 20:
                records.append({"season": season, "team_id": abbreviation, "case": "regular_season",
                                "included": False, "reason": "fewer_than_20_games"})
                continue
            train_ids, later_ids = schedule_ids[:20], schedule_ids[20:]
            result = _run_api_case(season, "Regular Season", team_id, abbreviation,
                                   "regular_season", train_ids, later_ids, logs, positions,
                                   names, raw_cache, root, args.api_delay,
                                   args.min_present_games, args.min_absence_games)
            records.append(result)
            print(f"{season} {abbreviation}: {'saved' if result.get('included') else result.get('reason')}", flush=True)

    if args.playoff_cases_csv:
        playoff_specs = _playoff_cases(args.playoff_cases_csv)
        for season, team_value, case_name, train_ids, absence_ids, hub_override in playoff_specs:
            if args.season and season != args.season:
                continue
            team = next((t for t in team_list if t["abbreviation"] == team_value or str(t["id"]) == str(team_value)), None)
            if team is None:
                records.append({"season": season, "team_id": team_value, "case": case_name,
                                "included": False, "reason": "unknown_team"})
                continue
            playoff_logs = _fetch_player_game_logs(season, "Playoffs", raw_cache, args.api_delay)
            positions, names = _fetch_positions(season, team_list, positions_cache, args.api_delay)
            result = _run_api_case(season, "Playoffs", int(team["id"]), team["abbreviation"],
                                   case_name, train_ids, absence_ids, playoff_logs, positions,
                                   names, raw_cache, root, args.api_delay, 1, 1, hub_override)
            records.append(result)
    pd.DataFrame(records).to_csv(root / "case_summary.csv", index=False)
    print(f"Saved mined-data analysis and case summary in {root}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--passes-csv", help="Game-level directed passer/receiver edge CSV (CSV mode)")
    parser.add_argument("--minutes-csv", help="Player-game minutes and appearance CSV (CSV mode)")
    parser.add_argument("--players-csv", help="Optional player_id,name,position CSV")
    parser.add_argument("--output-dir", required=True, help="Folder for network matrices, figures, and audit tables")
    parser.add_argument("--season", help="Optional regular-season filter, such as 2024-25")
    parser.add_argument("--team", help="Optional team ID/code filter")
    parser.add_argument("--mine-seasons", help="Fetch data from NBA Stats for comma-separated seasons, e.g. 2024-25,2023-24")
    parser.add_argument("--cache-dir", help="Optional NBA response cache directory (default: OUTPUT_DIR/nba_api_cache)")
    parser.add_argument("--api-delay", type=float, default=0.7, help="Minimum seconds between NBA Stats requests (default: 0.7)")
    parser.add_argument("--min-present-games", type=int, default=15)
    parser.add_argument("--min-absence-games", type=int, default=10)
    parser.add_argument("--playoff-cases-csv", help="Optional cases file with pre-absence and absence game IDs separated by semicolons")
    args = parser.parse_args()

    if args.api_delay < 0:
        parser.error("--api-delay must be zero or greater")
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    if args.mine_seasons:
        try:
            import nba_api  # noqa: F401
        except ImportError as exc:
            raise SystemExit("NBA mining requires nba_api. Install it with: python -m pip install nba_api") from exc
        mine_and_run(args)
        return

    if not args.passes_csv or not args.minutes_csv:
        parser.error("Choose --mine-seasons for NBA data retrieval, or provide both --passes-csv and --minutes-csv.")

    passes, minutes, players = _load_inputs(args)
    case_specs = _regular_season_cases(passes, minutes, args.season, args.team)
    if args.playoff_cases_csv:
        case_specs.extend(_playoff_cases(args.playoff_cases_csv))
    if not case_specs:
        raise SystemExit("No cases found for the requested filters.")

    records = []
    for season, team_id, case_name, train_games, eval_games, hub_override in case_specs:
        if len(train_games) < 20 and case_name == "regular_season":
            records.append({"season": season, "team_id": team_id, "case": case_name,
                            "included": False, "reason": "fewer_than_20_training_games"})
            continue
        min_present = args.min_present_games if case_name == "regular_season" else 1
        min_absent = args.min_absence_games if case_name == "regular_season" else 1
        try:
            records.append(_make_case(season, team_id, case_name, passes, minutes, players,
                                      train_games, eval_games, out_root,
                                      min_present, min_absent,
                                      hub_override))
        except (ValueError, AssertionError, ZeroDivisionError) as exc:
            records.append({"season": season, "team_id": team_id, "case": case_name,
                            "included": False, "reason": f"model_error: {exc}"})
    summary = pd.DataFrame(records)
    summary.to_csv(out_root / "case_summary.csv", index=False)
    print(f"Saved case summary: {out_root / 'case_summary.csv'}")
    print(f"Included cases: {int(summary.included.fillna(False).sum()) if 'included' in summary else 0} / {len(summary)}")


if __name__ == "__main__":
    main()

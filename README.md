# NBA Passing Networks: Post-Failure Redistribution

This repository contains the project documentation, presentation, and Python implementation. The research question, model design, formulas, and evaluation are explained in [Documentation.pdf](Documentation.pdf); this README focuses on installing and running the script.

## Data collection

The script supports NBA Stats retrieval and prepared CSV inputs.

### Fetch data from NBA Stats

Install the dependencies below, then run:

```bash
python Passing_Networks.py --mine-seasons 2024-25 --output-dir outputs
```

Multiple seasons can be requested with commas. To run a single team, use its abbreviation or NBA team ID:

```bash
python Passing_Networks.py --mine-seasons 2024-25,2023-24 --team GSW --output-dir outputs
```

The retrieval mode uses NBA Stats game logs for schedules and minutes, roster data for names and positions, and passing dashboards for passer-to-teammate pass totals. It queries selected date ranges and aggregates the resulting directed passing profiles into each model window. **It does not download play-by-play sequences or create a separate per-game passing-edge file.** Successful raw API responses are cached in `outputs/nba_api_cache/` by default, so reruns can reuse them.

The code uses the `PlayerGameLogs`, `PlayerDashPtPass`, `CommonTeamRoster`, and `LeagueDashPtStats` endpoints. See the [`nba_api` endpoint guide](https://github.com/swar/nba_api/blob/master/docs/nba_api/stats/endpoint_guide.md). NBA Stats availability and responses can change; the first download may take time or fail when the service is unavailable.

Default regular-season inclusion thresholds are at least 15 hub-present games in the first 20 and at least 10 later hub-absent games. Change these with `--min-present-games` and `--min-absence-games`.

For playoff cases, supply `--playoff-cases-csv` with columns `season,team_id,case,training_game_ids,absence_game_ids`; an optional `hub_id` column can specify the hub. Separate game IDs with semicolons. The listed game IDs must exist in the selected NBA Stats playoff logs.

### Use prepared CSV files

```bash
python Passing_Networks.py \
  --passes-csv passes.csv \
  --minutes-csv minutes.csv \
  --players-csv players.csv \
  --output-dir outputs
```

Required `passes.csv` columns:

```text
season,team_id,game_id,game_date,game_type,passer_id,receiver_id,passes
```

Required `minutes.csv` columns:

```text
season,team_id,game_id,game_date,game_type,player_id,minutes
```

Optional `players.csv` columns:

```text
player_id,name,position
```

Use stable player and team IDs. `game_type` should identify regular-season or playoff games. Minutes are numeric in CSV mode. Include an `appeared` column when available; otherwise positive minutes indicate an appearance. Self-passes are removed, and negative pass counts or minutes are rejected.

## Requirements

Use Python 3.10 or newer. The script uses Python's `|` type-annotation syntax and pandas' `include_groups=False` argument.

Minimum versions inferred from the code (these are not an exact, tested lockfile):

| Package | Minimum version |
| --- | ---: |
| numpy | 1.23 |
| pandas | 2.2.0 |
| matplotlib | 3.5 |
| networkx | 2.8 |
| nba_api | 1.12.0 (NBA Stats retrieval only) |

Install with:

```bash
python -m pip install "numpy>=1.23" "pandas>=2.2.0" "matplotlib>=3.5" "networkx>=2.8" "nba_api>=1.12.0"
```

The project does not yet pin an exact environment. For a fully repeatable run, record the installed package versions (for example, with `python -m pip freeze`).

## Output files

The output directory contains `case_summary.csv`. Each included season/team/case has a folder with:

- `early_hub_present.csv`: directed matrix used as the forecast starting point
- `predicted_network.csv`: network with the hub's edges redistributed
- `actual_hub_absent.csv`: matrix from the evaluation games
- `delete_hub_baseline.csv`: matrix with hub edges removed and no redistribution
- `replacement_roles.csv`: forecast minutes and sender/receiver shares
- `four_networks.png`: side-by-side network figures
- `method_details.json`: game IDs, entropy and connection errors, and calculation details

The API cache also stores a player-game-log CSV for each mined season. Case outputs are written under `<output-dir>/<season>/<team>/<case>/`.


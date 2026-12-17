"""Turn the cleaned team-level frame into one modelling row per game."""

from pathlib import Path

import pandas as pd

# Box score columns that belong to a single team and get a home_/away_ prefix.
#
# The raw *_PCT columns are deliberately excluded: they are redundant given
# makes and attempts, they are undefined when a team takes zero attempts
# (BOS took 0 free throws on 2024-04-09, the only null in the dataset), and
# averaging per-game rates over a window is the wrong way to aggregate them.
# Rates are recomputed from summed makes and attempts where needed.
TEAM_STATS = [
    "TEAM_ID",
    "TEAM_ABBREVIATION",
    "PTS",
    "FGM",
    "FGA",
    "FG3M",
    "FG3A",
    "FTM",
    "FTA",
    "OREB",
    "DREB",
    "REB",
    "AST",
    "STL",
    "BLK",
    "TOV",
    "PF",
]

# Columns that describe the game itself and are identical on both rows.
GAME_KEYS = ["GAME_ID", "GAME_DATE", "season", "season_type"]


def to_game_level(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse two team rows per game into one row, with the home win target.

    Expects the output of ``clean_games``: exactly two rows per GAME_ID, one
    of them flagged ``is_home``.
    """
    side_frames = {}
    for side, is_home in (("home", True), ("away", False)):
        side_df = df.loc[df["is_home"] == is_home, GAME_KEYS + TEAM_STATS].copy()
        side_df = side_df.rename(columns={c: f"{side}_{c.lower()}" for c in TEAM_STATS})
        side_frames[side] = side_df

    away = side_frames["away"].drop(columns=["GAME_DATE", "season", "season_type"])
    games = side_frames["home"].merge(away, on="GAME_ID", how="inner", validate="one_to_one")

    games = games.rename(
        columns={
            "GAME_ID": "game_id",
            "GAME_DATE": "game_date",
            "home_team_abbreviation": "home_team",
            "away_team_abbreviation": "away_team",
        }
    )
    games["home_win"] = games["home_pts"] > games["away_pts"]

    return games.sort_values(["game_date", "game_id"]).reset_index(drop=True)


def save_features(df: pd.DataFrame, processed_dir: Path) -> Path:
    processed_dir.mkdir(parents=True, exist_ok=True)
    path = processed_dir / "games_features.parquet"
    df.to_parquet(path, index=False)

    return path

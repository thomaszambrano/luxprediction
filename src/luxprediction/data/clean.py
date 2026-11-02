from pathlib import Path

import pandas as pd


def load_raw(raw_dir: Path) -> pd.DataFrame:
    files = sorted(raw_dir.glob("games_*.parquet"))
    if not files:
        raise FileNotFoundError(f"No parquet files found in {raw_dir}")

    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def clean_games(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["season_type"] = df["SEASON_ID"].str[0]
    df["season"] = df["SEASON_ID"].str[1:].astype(int)

    df = df[df["season_type"].isin(["2", "4", "5", "6"])]

    df["GAME_DATE"] = pd.to_datetime(df["GAME_DATE"])

    has_at = df["MATCHUP"].str.contains("@", regex=False)

    parts = df["MATCHUP"].str.split(r" vs\. | @ ", regex=True)
    first = parts.str[0].str.strip()
    second = parts.str[1].str.strip()

    home_team = second.where(has_at, first)
    df["is_home"] = df["TEAM_ABBREVIATION"] == home_team

    df = df[(df["PTS"] > 0) & (df["MIN"] > 0)]

    game_counts = df.groupby("GAME_ID")["GAME_ID"].transform("size")
    df = df[game_counts == 2]

    return df


def save_interim(df: pd.DataFrame, interim_dir: Path) -> Path:

    interim_dir.mkdir(parents=True, exist_ok=True)
    path = interim_dir / "games_clean.parquet"
    df.to_parquet(path, index=False)

    return path

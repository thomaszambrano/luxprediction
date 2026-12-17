import logging
import time
from pathlib import Path

import pandas as pd
from nba_api.stats.endpoints import leaguegamefinder

logger = logging.getLogger(__name__)


def fetch_season(season: str) -> pd.DataFrame:
    gamefinder = leaguegamefinder.LeagueGameFinder(season_nullable=season, league_id_nullable="00")
    df = gamefinder.get_data_frames()[0]
    assert isinstance(df, pd.DataFrame)
    return df


def save_raw(df: pd.DataFrame, season: str, raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    ruta = raw_dir / f"games_{season}.parquet"
    df.to_parquet(ruta, index=False)

    return ruta


def ingest_seasons(seasons: list[str], raw_dir: Path, overwrite: bool = False) -> None:
    for season in seasons:
        path = raw_dir / f"games_{season}.parquet"

        if path.exists() and not overwrite:
            logger.info("Skipping %s, already downloaded", season)
            continue

        logger.info("Fetching %s", season)
        df = fetch_season(season)
        save_raw(df, season, raw_dir)
        logger.info("Saved %s rows for %s", len(df), season)

        time.sleep(2)


def season_label(start_year: int) -> str:
    """The API's name for a season, e.g. 2026 -> "2026-27"."""
    return f"{start_year}-{str(start_year + 1)[-2:]}"


def season_range(start_year: int, end_year: int) -> list[str]:
    return [season_label(year) for year in range(start_year, end_year + 1)]

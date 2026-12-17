"""The league schedule, including games that have not been played.

``LeagueGameFinder`` only returns finished games, so it cannot say who plays
tomorrow. ``ScheduleLeagueV2`` returns a whole season at once, played or not,
which is the one thing a forecast needs and the training pipeline never had
to ask for.

The column names here match what the feature code expects, so a scheduled
game can go straight into ``features.upcoming.build_upcoming``.
"""

import logging
from pathlib import Path
from typing import Any

import pandas as pd
from nba_api.stats.endpoints import scheduleleaguev2

from luxprediction.data.ingest import season_label

logger = logging.getLogger(__name__)

# ScheduleLeagueV2 reports status as a code; only SCHEDULED games need a
# prediction, and LIVE ones are already under way.
SCHEDULED = 1
LIVE = 2
FINAL = 3

# Game ids encode the season type in their third digit, the same code
# SEASON_ID carries in the historical data, so the two agree by construction:
# 1 preseason, 2 regular season, 3 all-star, 4 playoffs, 5 play-in, 6 cup final.
REGULAR_SEASON = "2"
PREDICTABLE_TYPES = ("2", "4", "5", "6")


def current_season(today: pd.Timestamp | None = None) -> int:
    """The season that is under way, named by the year it started in.

    A season runs from October to the following June, so anything before
    August belongs to the season that started the previous year.
    """
    day = pd.Timestamp(today) if today is not None else pd.Timestamp.today()
    return int(day.year if day.month >= 8 else day.year - 1)


def fetch_schedule(season: int) -> pd.DataFrame:
    """Every game of ``season`` as the league currently lists it.

    ``season`` is the year the season starts in, matching the historical data.
    """
    endpoint = scheduleleaguev2.ScheduleLeagueV2(season=season_label(season), league_id="00")
    raw: Any = endpoint.get_data_frames()[0]
    assert isinstance(raw, pd.DataFrame)

    schedule = pd.DataFrame(
        {
            "game_id": raw["gameId"],
            "game_date": pd.to_datetime(raw["gameDate"]).dt.normalize(),
            "season": season,
            "season_type": raw["gameId"].str[2],
            "home_team": raw["homeTeam_teamTricode"],
            "away_team": raw["awayTeam_teamTricode"],
            "status": raw["gameStatus"].astype(int),
            "status_text": raw["gameStatusText"].str.strip(),
            "tipoff_utc": pd.to_datetime(raw["gameDateTimeUTC"], errors="coerce", utc=True),
            "arena": raw["arenaName"],
        }
    )

    return schedule.sort_values(["game_date", "game_id"], ignore_index=True)


def unplayed(
    schedule: pd.DataFrame,
    season_types: tuple[str, ...] = PREDICTABLE_TYPES,
) -> pd.DataFrame:
    """Games that have not tipped off, of the types the model is trained on.

    Preseason and all-star games are dropped: the historical data excludes
    them, so the model has never seen a game of either kind.
    """
    scheduled = schedule["status"] == SCHEDULED
    return schedule[scheduled & schedule["season_type"].isin(season_types)].reset_index(drop=True)


def slate(schedule: pd.DataFrame, on: str | pd.Timestamp) -> pd.DataFrame:
    """The unplayed games of a single date."""
    day = pd.Timestamp(on).normalize()
    games = unplayed(schedule)
    return games[games["game_date"] == day].reset_index(drop=True)


def next_slate(schedule: pd.DataFrame) -> pd.DataFrame:
    """The next date that still has unplayed games, and all of its games."""
    games = unplayed(schedule)
    if games.empty:
        raise ValueError("the schedule has no unplayed games left")

    return slate(schedule, games["game_date"].min())


def save_schedule(schedule: pd.DataFrame, season: int, raw_dir: Path) -> Path:
    """A schedule is a snapshot: games get postponed, so keep it dated."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"schedule_{season_label(season)}.parquet"
    schedule.to_parquet(path, index=False)

    return path

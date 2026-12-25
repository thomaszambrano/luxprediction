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


def as_utc(moment: str | pd.Timestamp | None) -> pd.Timestamp:
    """Now, or the given moment, in UTC. A naive input is read as UTC."""
    if moment is None:
        return pd.Timestamp.now(tz="UTC")

    stamp = pd.Timestamp(moment)
    return stamp.tz_localize("UTC") if stamp.tzinfo is None else stamp.tz_convert("UTC")


def unplayed(
    schedule: pd.DataFrame,
    season_types: tuple[str, ...] = PREDICTABLE_TYPES,
    now: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Games that have not tipped off, of the types the model is trained on.

    Preseason and all-star games are dropped: the historical data excludes
    them, so the model has never seen a game of either kind.

    The status alone is not enough. The NBA's feed lags, and a game can still
    read SCHEDULED minutes after the ball is in the air -- which is how a
    prediction once got logged two minutes into a game it claimed to forecast.
    The tip-off time is checked too, and it wins when the two disagree. A game
    with no published tip-off time falls back to its status.
    """
    moment = as_utc(now)
    scheduled = schedule["status"] == SCHEDULED
    started = schedule["tipoff_utc"].notna() & (schedule["tipoff_utc"] <= moment)

    kept = scheduled & ~started & schedule["season_type"].isin(season_types)
    return schedule[kept].reset_index(drop=True)


def slate(
    schedule: pd.DataFrame,
    on: str | pd.Timestamp,
    now: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """The unplayed games of a single date."""
    day = pd.Timestamp(on).normalize()
    games = unplayed(schedule, now=now)
    return games[games["game_date"] == day].reset_index(drop=True)


def next_slate(schedule: pd.DataFrame, now: str | pd.Timestamp | None = None) -> pd.DataFrame:
    """The next date that still has unplayed games, and all of its games.

    If every game of today has already tipped off, the next slate is
    tomorrow's. Rolling forward is the right answer: there is nothing left to
    forecast today.
    """
    games = unplayed(schedule, now=now)
    if games.empty:
        raise ValueError("the schedule has no unplayed games left")

    return slate(schedule, games["game_date"].min(), now=now)


def save_schedule(schedule: pd.DataFrame, season: int, raw_dir: Path) -> Path:
    """A schedule is a snapshot: games get postponed, so keep it dated."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    path = raw_dir / f"schedule_{season_label(season)}.parquet"
    schedule.to_parquet(path, index=False)

    return path

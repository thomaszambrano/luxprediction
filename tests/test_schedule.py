from pathlib import Path

import pandas as pd
import pytest

from luxprediction.data.ingest import season_label
from luxprediction.data.schedule import (
    FINAL,
    LIVE,
    SCHEDULED,
    as_utc,
    next_slate,
    save_schedule,
    slate,
    unplayed,
)

# The schedule tests pin the clock. Without it they would pass until the
# fixture dates slid into the past and then start failing on their own.
BEFORE_ANY_TIPOFF = "2026-10-01T00:00:00Z"


def make_schedule(rows: list[tuple[str, str, str, str, int]]) -> pd.DataFrame:
    """Rows of (game_id, date, home, away, status)."""
    return pd.DataFrame(
        {
            "game_id": [r[0] for r in rows],
            "game_date": pd.to_datetime([r[1] for r in rows]),
            "season": 2026,
            "season_type": [r[0][2] for r in rows],
            "home_team": [r[2] for r in rows],
            "away_team": [r[3] for r in rows],
            "status": [r[4] for r in rows],
            "status_text": "",
            "tipoff_utc": pd.to_datetime([f"{r[1]}T00:00:00Z" for r in rows], utc=True),
            "arena": "",
        }
    )


def test_season_label_spans_two_years() -> None:
    assert season_label(2026) == "2026-27"
    assert season_label(1999) == "1999-00"


def test_unplayed_keeps_only_scheduled_games() -> None:
    schedule = make_schedule(
        [
            ("0022600001", "2026-12-17", "BOS", "LAL", FINAL),
            ("0022600002", "2026-12-17", "MIA", "NYK", LIVE),
            ("0022600003", "2026-12-18", "DEN", "PHX", SCHEDULED),
        ]
    )

    assert list(unplayed(schedule, now=BEFORE_ANY_TIPOFF)["game_id"]) == ["0022600003"]


def test_unplayed_drops_preseason_and_all_star() -> None:
    schedule = make_schedule(
        [
            ("0012600001", "2026-10-05", "BOS", "LAL", SCHEDULED),  # preseason
            ("0032600001", "2027-02-14", "ATL", "CHI", SCHEDULED),  # all-star
            ("0022600001", "2026-12-18", "DEN", "PHX", SCHEDULED),
            ("0042600001", "2027-04-20", "OKC", "MIN", SCHEDULED),  # playoffs
        ]
    )

    assert list(unplayed(schedule, now=BEFORE_ANY_TIPOFF)["game_id"]) == [
        "0022600001",
        "0042600001",
    ]


def test_slate_returns_one_date() -> None:
    schedule = make_schedule(
        [
            ("0022600001", "2026-12-17", "BOS", "LAL", SCHEDULED),
            ("0022600002", "2026-12-18", "MIA", "NYK", SCHEDULED),
            ("0022600003", "2026-12-18", "DEN", "PHX", SCHEDULED),
        ]
    )

    assert list(slate(schedule, "2026-12-18", now=BEFORE_ANY_TIPOFF)["game_id"]) == [
        "0022600002",
        "0022600003",
    ]


def test_slate_never_returns_a_played_game() -> None:
    schedule = make_schedule(
        [
            ("0022600001", "2026-12-17", "BOS", "LAL", FINAL),
            ("0022600002", "2026-12-17", "MIA", "NYK", SCHEDULED),
        ]
    )

    assert list(slate(schedule, "2026-12-17", now=BEFORE_ANY_TIPOFF)["game_id"]) == ["0022600002"]


def test_next_slate_skips_days_that_are_already_played() -> None:
    schedule = make_schedule(
        [
            ("0022600001", "2026-12-17", "BOS", "LAL", FINAL),
            ("0022600002", "2026-12-18", "MIA", "NYK", SCHEDULED),
            ("0022600003", "2026-12-19", "DEN", "PHX", SCHEDULED),
        ]
    )

    nxt = next_slate(schedule, now=BEFORE_ANY_TIPOFF)

    assert list(nxt["game_id"]) == ["0022600002"]
    assert nxt["game_date"].iloc[0] == pd.Timestamp("2026-12-18")


def test_next_slate_raises_when_the_season_is_over() -> None:
    schedule = make_schedule([("0022600001", "2026-12-17", "BOS", "LAL", FINAL)])

    with pytest.raises(ValueError, match="no unplayed games"):
        next_slate(schedule, now=BEFORE_ANY_TIPOFF)


def test_schedule_carries_the_columns_the_feature_builder_needs() -> None:
    from luxprediction.features.upcoming import SCHEDULE_COLUMNS

    schedule = make_schedule([("0022600001", "2026-12-17", "BOS", "LAL", SCHEDULED)])

    assert set(SCHEDULE_COLUMNS) <= set(unplayed(schedule, now=BEFORE_ANY_TIPOFF).columns)


def test_save_schedule_is_dated_by_season(tmp_path: Path) -> None:
    schedule = make_schedule([("0022600001", "2026-12-17", "BOS", "LAL", SCHEDULED)])

    path = save_schedule(schedule, 2026, tmp_path)

    assert path.name == "schedule_2026-27.parquet"
    assert len(pd.read_parquet(path)) == 1


def test_a_game_that_has_tipped_off_is_dropped_even_if_the_status_lags() -> None:
    """The bug this guards: the NBA feed can read SCHEDULED after tip-off.

    A prediction for NYK-SAS was logged two minutes into the game because the
    status had not flipped yet. The tip-off time is the authority.
    """
    schedule = make_schedule(
        [
            ("0022600010", "2026-12-25", "NYK", "SAS", SCHEDULED),
            ("0022600011", "2026-12-25", "BOS", "MIA", SCHEDULED),
        ]
    )
    schedule.loc[0, "tipoff_utc"] = pd.Timestamp("2026-12-25T17:00:00Z")
    schedule.loc[1, "tipoff_utc"] = pd.Timestamp("2026-12-25T19:30:00Z")

    still_open = unplayed(schedule, now="2026-12-25T17:01:58Z")

    assert list(still_open["game_id"]) == ["0022600011"]


def test_a_game_without_a_tipoff_time_falls_back_to_its_status() -> None:
    schedule = make_schedule([("0022600010", "2026-12-25", "NYK", "SAS", SCHEDULED)])
    schedule.loc[0, "tipoff_utc"] = pd.NaT

    assert len(unplayed(schedule, now="2026-12-25T23:00:00Z")) == 1


def test_next_slate_rolls_forward_when_todays_games_have_all_started() -> None:
    schedule = make_schedule(
        [
            ("0022600010", "2026-12-25", "NYK", "SAS", SCHEDULED),
            ("0022600020", "2026-12-26", "DEN", "PHX", SCHEDULED),
        ]
    )
    schedule.loc[0, "tipoff_utc"] = pd.Timestamp("2026-12-25T17:00:00Z")
    schedule.loc[1, "tipoff_utc"] = pd.Timestamp("2026-12-26T18:00:00Z")

    nxt = next_slate(schedule, now="2026-12-25T20:00:00Z")

    assert list(nxt["game_id"]) == ["0022600020"]


def test_a_naive_moment_is_read_as_utc() -> None:
    assert as_utc("2026-12-25T17:00:00") == pd.Timestamp("2026-12-25T17:00:00Z")
    assert as_utc(pd.Timestamp("2026-12-25T12:00:00-05:00")) == pd.Timestamp("2026-12-25T17:00:00Z")

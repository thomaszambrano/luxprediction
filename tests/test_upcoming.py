import pandas as pd
import pytest
from conftest import make_games

from luxprediction.features.build import to_game_level
from luxprediction.features.rolling import build_features
from luxprediction.features.upcoming import build_upcoming, current_form


def schedule(home: str, away: str, date: str, season: int = 2023) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "game_id": ["9999999999"],
            "game_date": [pd.Timestamp(date)],
            "season": [season],
            "home_team": [home],
            "away_team": [away],
        }
    )


def test_rejects_a_schedule_missing_columns() -> None:
    history = to_game_level(make_games([(110, 100)] * 6))

    with pytest.raises(ValueError, match="missing columns"):
        build_upcoming(pd.DataFrame({"game_id": ["1"]}), history)


def test_form_covers_the_last_completed_games() -> None:
    history = to_game_level(make_games([(110, 100)] * 5))

    form = current_form(history, season=2023)

    assert form.loc["BOS", "win_pct_5"] == 1.0
    assert form.loc["BOS", "pts_for_avg_5"] == 110.0
    assert form.loc["BOS", "games_played"] == 5


def test_form_is_null_before_the_window_fills() -> None:
    form = current_form(to_game_level(make_games([(110, 100)] * 4)), season=2023)

    assert bool(form["win_pct_5"].isna().loc["BOS"])
    assert form.loc["BOS", "games_played"] == 4


def test_form_ignores_other_seasons() -> None:
    old = make_games([(110, 100)] * 6, season_id="22022", start="2023-01-01")
    new = make_games([(90, 120)] * 6, season_id="22023", start="2024-01-01")
    history = to_game_level(pd.concat([old, new], ignore_index=True))

    assert current_form(history, season=2023).loc["BOS", "win_pct_5"] == 0.0
    assert current_form(history, season=2022).loc["BOS", "win_pct_5"] == 1.0


def test_rest_days_count_from_the_last_completed_game() -> None:
    history = to_game_level(make_games([(110, 100)] * 6, start="2024-01-01", gap_days=2))
    # Last game sits on 2024-01-11; the scheduled game is three days later.
    upcoming = build_upcoming(schedule("BOS", "DAL", "2024-01-14"), history)

    assert upcoming["home_rest_days"].item() == 3.0
    assert bool(upcoming["home_is_back_to_back"].item()) is False


def test_detects_a_scheduled_back_to_back() -> None:
    history = to_game_level(make_games([(110, 100)] * 6, start="2024-01-01", gap_days=2))
    upcoming = build_upcoming(schedule("BOS", "DAL", "2024-01-12"), history)

    assert bool(upcoming["home_is_back_to_back"].item()) is True


def test_a_winning_team_carries_the_higher_rating() -> None:
    history = to_game_level(make_games([(130, 90)] * 8))

    upcoming = build_upcoming(schedule("BOS", "DAL", "2024-02-01"), history)

    assert upcoming["elo_diff"].item() > 0
    assert upcoming["elo_expected_home_win"].item() > 0.5


def test_unknown_team_falls_back_to_the_initial_rating() -> None:
    history = to_game_level(make_games([(110, 100)] * 6))

    upcoming = build_upcoming(schedule("BOS", "POR", "2024-02-01"), history)

    assert upcoming["away_elo_pre"].item() == 1500.0


def test_matches_the_training_pipeline_for_the_same_game() -> None:
    """The decisive check: a scheduled game must get the features the training
    pipeline would have given it, or the model is scored on a distribution it
    never saw."""
    played = make_games([(110, 100)] * 10 + [(95, 105)] * 3, start="2024-01-01", gap_days=2)
    full = to_game_level(played)

    # Treat the final game as if it had not happened yet.
    history = full.iloc[:-1]
    final = full.iloc[-1]
    scheduled = pd.DataFrame(
        {
            "game_id": [final["game_id"]],
            "game_date": [final["game_date"]],
            "season": [final["season"]],
            "home_team": [final["home_team"]],
            "away_team": [final["away_team"]],
        }
    )

    from_training = build_features(full).iloc[-1]
    from_schedule = build_upcoming(scheduled, history).iloc[0]

    # The home side has a full history, so these carry real values and the
    # comparison below cannot pass by comparing nothing to nothing.
    for column in ("home_win_pct_10", "home_net_rating_10", "home_efg_pct_10"):
        assert not pd.isna(from_training[column]), column
        assert not pd.isna(from_schedule[column]), column

    for column in (
        "home_win_pct_5",
        "home_win_pct_10",
        "home_pts_for_avg_10",
        "home_net_rating_10",
        "home_efg_pct_10",
        "home_rest_days",
        "net_rating_diff_10",
        "rest_diff",
    ):
        assert from_schedule[column] == pytest.approx(from_training[column], nan_ok=True), column


def test_opening_night_has_no_form_but_still_builds() -> None:
    """The first games of a season have no history in that season at all.
    Elo carries over; every window is undefined."""
    last_season = to_game_level(make_games([(110, 100)] * 10, season_id="22022"))
    scheduled = schedule("BOS", "DAL", "2024-10-22", season=2023)

    built = build_upcoming(scheduled, last_season)

    assert len(built) == 1
    assert pd.isna(built["home_win_pct_10"].iloc[0])
    assert bool(built["home_games_played"].isna().iloc[0])
    # Elo is the one thing that survives the season boundary.
    assert built["home_elo_pre"].iloc[0] != built["away_elo_pre"].iloc[0]


def test_current_form_is_empty_when_the_season_has_not_started() -> None:
    history = to_game_level(make_games([(110, 100)] * 5, season_id="22022"))

    form = current_form(history, season=2023)

    assert form.empty
    assert "win_pct_10" in form.columns

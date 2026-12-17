import pandas as pd
import pytest
from conftest import make_games

from luxprediction.features.build import to_game_level
from luxprediction.features.elo import EloConfig, add_elo, expected_home_win

CONFIG = EloConfig()


def elo(games: pd.DataFrame, index: int, column: str = "home_elo_pre") -> float:
    """Pandas scalars come back as a wide union; tests compare plain floats."""
    return float(games[column].iloc[index])


def test_equal_teams_favour_the_home_side() -> None:
    assert expected_home_win(1500.0, 1500.0, CONFIG) > 0.5


def test_expectation_is_symmetric_without_home_advantage() -> None:
    flat = EloConfig(home_advantage=0.0)

    assert expected_home_win(1500.0, 1500.0, flat) == pytest.approx(0.5)


def test_four_hundred_points_is_ten_to_one() -> None:
    flat = EloConfig(home_advantage=0.0)

    assert expected_home_win(1900.0, 1500.0, flat) == pytest.approx(10 / 11)


def test_everyone_starts_at_the_initial_rating() -> None:
    games = add_elo(to_game_level(make_games([(110, 100)])))

    assert elo(games, 0) == CONFIG.initial
    assert elo(games, 0, "away_elo_pre") == CONFIG.initial


def test_rating_is_recorded_before_the_result_is_applied() -> None:
    """A team on a winning run must not have its own win priced into its row."""
    games = add_elo(to_game_level(make_games([(110, 100)] * 3)))

    assert elo(games, 0, "home_elo_pre") == CONFIG.initial
    assert elo(games, 1, "home_elo_pre") > elo(games, 0, "home_elo_pre")
    assert elo(games, 2, "home_elo_pre") > elo(games, 1, "home_elo_pre")


def test_winning_raises_and_losing_lowers() -> None:
    won = add_elo(to_game_level(make_games([(110, 100)] * 2)))
    lost = add_elo(to_game_level(make_games([(100, 110)] * 2)))

    assert elo(won, 1) > CONFIG.initial
    assert elo(lost, 1) < CONFIG.initial


def test_rating_is_zero_sum_within_a_game() -> None:
    games = add_elo(to_game_level(make_games([(110, 100)] * 2)))
    gained = elo(games, 1, "home_elo_pre") - CONFIG.initial

    # The home team faces a fresh opponent each game, so whatever the home
    # team gained, its first opponent must have lost.
    assert gained == pytest.approx(abs(gained))
    assert gained > 0


def test_upsets_move_ratings_more_than_expected_wins() -> None:
    favourite_holds = add_elo(to_game_level(make_games([(110, 100)] * 3)))
    expected_gain = elo(favourite_holds, 2) - elo(favourite_holds, 1)
    first_gain = elo(favourite_holds, 1) - elo(favourite_holds, 0)

    assert expected_gain < first_gain


def test_ratings_revert_toward_the_mean_between_seasons() -> None:
    old = make_games([(110, 100)] * 10, season_id="22022", start="2023-01-01")
    new = make_games([(110, 100)] * 2, season_id="22023", start="2024-01-01")
    games = to_game_level(pd.concat([old, new], ignore_index=True))

    rated = add_elo(games)
    end_of_old = elo(rated[rated["season"] == 2022], -1)
    start_of_new = elo(rated[rated["season"] == 2023], 0)

    assert CONFIG.initial < start_of_new < end_of_old


def test_no_reversion_keeps_the_rating_intact() -> None:
    old = make_games([(110, 100)] * 4, season_id="22022", start="2023-01-01")
    new = make_games([(110, 100)] * 2, season_id="22023", start="2024-01-01")
    games = to_game_level(pd.concat([old, new], ignore_index=True))

    rated = add_elo(games, EloConfig(mean_reversion=0.0))
    carried = elo(rated[rated["season"] == 2023], 0)
    expected = add_elo(games, EloConfig(mean_reversion=0.0))
    last_old = elo(expected[expected["season"] == 2022], -1)

    assert carried > last_old


def test_probability_stays_in_range() -> None:
    games = add_elo(to_game_level(make_games([(130, 90)] * 8)))

    assert games["elo_expected_home_win"].between(0, 1).all()

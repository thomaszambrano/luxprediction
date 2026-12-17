import pandas as pd
from conftest import make_clean_game, make_games

from luxprediction.features.build import to_game_level
from luxprediction.features.rolling import (
    add_rest,
    build_features,
    to_team_games,
)


def features(results: list[tuple[int, int]], **kwargs: object) -> pd.DataFrame:
    games = to_game_level(make_games(results, **kwargs))  # type: ignore[arg-type]
    return build_features(games)


def test_explodes_into_two_rows_per_game() -> None:
    games = to_game_level(make_clean_game())

    team_games = to_team_games(games)

    assert len(team_games) == 2
    assert set(team_games["team"]) == {"BOS", "DAL"}


def test_won_is_consistent_with_the_target() -> None:
    team_games = to_team_games(to_game_level(make_clean_game(home="BOS", pts=(110, 100))))

    assert team_games.loc[team_games["team"] == "BOS", "won"].item() is True
    assert team_games.loc[team_games["team"] == "DAL", "won"].item() is False


def test_first_game_of_season_has_no_rest() -> None:
    team_games = add_rest(to_team_games(to_game_level(make_games([(110, 100)] * 3))))
    focus = team_games[team_games["team"] == "BOS"].reset_index(drop=True)

    assert bool(focus["rest_days"].isna().iloc[0])
    assert focus.loc[0, "games_played"] == 0
    assert focus.loc[1, "rest_days"] == 2
    assert focus.loc[2, "games_played"] == 2


def test_detects_back_to_back() -> None:
    team_games = add_rest(to_team_games(to_game_level(make_games([(110, 100)] * 3, gap_days=1))))
    focus = team_games[team_games["team"] == "BOS"].reset_index(drop=True)

    assert bool(focus.loc[1, "is_back_to_back"]) is True


def test_form_never_includes_the_games_own_result() -> None:
    """Five wins then a loss: at game six the window must still read 1.0."""
    results = [(110, 100)] * 5 + [(90, 120)]

    focus = features(results)

    assert bool(focus.loc[5, "home_win"]) is False
    assert focus.loc[5, "home_win_pct_5"] == 1.0


def test_form_is_null_until_the_window_is_full() -> None:
    focus = features([(110, 100)] * 6)

    assert focus.loc[0:4, "home_win_pct_5"].isna().all()
    assert focus.loc[5, "home_win_pct_5"] == 1.0


def test_form_reflects_only_the_last_n_games() -> None:
    """Five losses then five wins: the window drops the losses entirely."""
    results = [(90, 120)] * 5 + [(110, 100)] * 5 + [(110, 100)]

    focus = features(results)

    assert focus.loc[10, "home_win_pct_5"] == 1.0
    assert focus.loc[5, "home_win_pct_5"] == 0.0


def test_point_averages_exclude_the_current_game() -> None:
    results = [(100, 90)] * 5 + [(200, 50)]

    focus = features(results)

    assert focus.loc[5, "home_pts_for_avg_5"] == 100.0
    assert focus.loc[5, "home_pts_against_avg_5"] == 90.0
    assert focus.loc[5, "home_net_rating_5"] == 10.0


def test_form_does_not_carry_across_seasons() -> None:
    old = make_games([(110, 100)] * 6, season_id="22022", start="2023-01-01")
    new = make_games([(110, 100)] * 6, season_id="22023", start="2024-01-01")
    games = to_game_level(pd.concat([old, new], ignore_index=True))

    built = build_features(games).sort_values("game_date").reset_index(drop=True)
    first_of_new_season = built[built["season"] == 2023].iloc[0]

    assert pd.isna(first_of_new_season["home_win_pct_5"])
    assert pd.isna(first_of_new_season["home_rest_days"])


def test_efg_is_rebuilt_from_sums_not_averaged() -> None:
    """eFG% must come from summed makes and attempts: (FGM + 0.5*FG3M) / FGA."""
    focus = features([(110, 100)] * 6)
    expected = (40 + 0.5 * 12) / 85

    assert focus.loc[5, "home_efg_pct_5"] == expected


def test_one_row_per_game_survives_the_join() -> None:
    games = to_game_level(make_games([(110, 100)] * 6))

    built = build_features(games)

    assert len(built) == len(games)
    assert built["game_id"].is_unique


def test_rest_diff_is_signed_from_the_home_side() -> None:
    games = to_game_level(make_clean_game())
    built = build_features(games)

    assert "rest_diff" in built.columns
    assert "net_rating_diff_10" in built.columns

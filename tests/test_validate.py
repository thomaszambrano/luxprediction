import pandas as pd
from conftest import make_clean_game

from luxprediction.data.validate import validate_games


def test_clean_data_has_no_problems() -> None:
    assert validate_games(make_clean_game()) == []


def test_detects_incomplete_game() -> None:
    df = make_clean_game().head(1)

    problems = validate_games(df)

    assert any("exactly 2 rows" in p for p in problems)


def test_detects_two_home_teams() -> None:
    df = make_clean_game()
    df["is_home"] = True

    problems = validate_games(df)

    assert any("exactly one home team" in p for p in problems)


def test_detects_no_home_team() -> None:
    df = make_clean_game()
    df["is_home"] = False

    problems = validate_games(df)

    assert any("exactly one home team" in p for p in problems)


def test_detects_zero_points() -> None:
    df = make_clean_game()
    df.loc[df.index[0], "PTS"] = 0

    problems = validate_games(df)

    assert any("zero points or minutes" in p for p in problems)


def test_detects_zero_minutes() -> None:
    df = make_clean_game()
    df.loc[df.index[0], "MIN"] = 0

    problems = validate_games(df)

    assert any("zero points or minutes" in p for p in problems)


def test_detects_null_date() -> None:
    df = make_clean_game()
    df.loc[df.index[0], "GAME_DATE"] = pd.NaT

    problems = validate_games(df)

    assert any("null game date" in p for p in problems)


def test_detects_unexpected_season_type() -> None:
    df = make_clean_game()
    df["season_type"] = "1"

    problems = validate_games(df)

    assert any("unexpected season types" in p for p in problems)


def test_reports_every_problem_at_once() -> None:
    df = make_clean_game()
    df["is_home"] = True
    df["season_type"] = "1"
    df.loc[df.index[0], "PTS"] = 0

    problems = validate_games(df)

    assert len(problems) == 3

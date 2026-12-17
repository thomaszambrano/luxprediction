import pandas as pd
from conftest import make_game

from luxprediction.data.clean import clean_games


def test_removes_preseason() -> None:
    preseason = make_game(game_id="0012300001", season_id="12023")
    regular = make_game(game_id="0022300001", season_id="22023")
    df = pd.concat([preseason, regular], ignore_index=True)

    result = clean_games(df)

    assert len(result) == 2
    assert result["GAME_ID"].unique().tolist() == ["0022300001"]


def test_derives_is_home() -> None:
    df = make_game(home="BOS", away="DAL")

    result = clean_games(df)

    assert result.loc[result["TEAM_ABBREVIATION"] == "BOS", "is_home"].item() is True
    assert result.loc[result["TEAM_ABBREVIATION"] == "DAL", "is_home"].item() is False


def test_removes_corrupt_rows() -> None:
    df = make_game(pts=(110, 0))

    result = clean_games(df)

    assert len(result) == 0


def test_removes_incomplete_games() -> None:
    complete = make_game(game_id="0022300001")
    incomplete = make_game(game_id="0022300002").head(1)
    df = pd.concat([complete, incomplete], ignore_index=True)

    result = clean_games(df)

    assert len(result) == 2
    assert result["GAME_ID"].unique().tolist() == ["0022300001"]

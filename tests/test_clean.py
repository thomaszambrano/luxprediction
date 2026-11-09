import pandas as pd

from luxprediction.data.clean import clean_games


def make_game(
    game_id: str = "0022300001",
    season_id: str = "22023",
    home: str = "BOS",
    away: str = "DAL",
    pts: tuple[int, int] = (110, 100),
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SEASON_ID": [season_id, season_id],
            "GAME_ID": [game_id, game_id],
            "GAME_DATE": ["2024-01-15", "2024-01-15"],
            "TEAM_ABBREVIATION": [home, away],
            "MATCHUP": [f"{home} vs. {away}", f"{away} @ {home}"],
            "PTS": [pts[0], pts[1]],
            "MIN": [240, 240],
        }
    )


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

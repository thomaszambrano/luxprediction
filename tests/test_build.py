import pandas as pd
import pytest
from conftest import make_clean_game

from luxprediction.features.build import to_game_level


def test_collapses_to_one_row_per_game() -> None:
    df = pd.concat(
        [make_clean_game(game_id="0022300001"), make_clean_game(game_id="0022300002")],
        ignore_index=True,
    )

    games = to_game_level(df)

    assert len(games) == 2
    assert games["game_id"].is_unique


def test_assigns_home_and_away_correctly() -> None:
    df = make_clean_game(home="BOS", away="DAL", pts=(110, 100))

    game = to_game_level(df).iloc[0]

    assert game["home_team"] == "BOS"
    assert game["away_team"] == "DAL"
    assert game["home_pts"] == 110
    assert game["away_pts"] == 100


def test_target_is_true_when_home_scores_more() -> None:
    df = make_clean_game(pts=(110, 100))

    assert to_game_level(df)["home_win"].item() is True


def test_target_is_false_when_away_scores_more() -> None:
    df = make_clean_game(pts=(100, 110))

    assert to_game_level(df)["home_win"].item() is False


def test_keeps_game_metadata_once() -> None:
    games = to_game_level(make_clean_game())

    assert "season" in games.columns
    assert "game_date" in games.columns
    assert not any(c.startswith(("home_season", "away_season")) for c in games.columns)


def test_sorts_chronologically() -> None:
    early = make_clean_game(game_id="0022300001")
    late = make_clean_game(game_id="0022300002")
    late["GAME_DATE"] = pd.Timestamp("2024-03-01")
    df = pd.concat([late, early], ignore_index=True)

    games = to_game_level(df)

    assert games["game_id"].tolist() == ["0022300001", "0022300002"]


def test_rejects_duplicated_game() -> None:
    df = pd.concat([make_clean_game(), make_clean_game()], ignore_index=True)

    with pytest.raises(pd.errors.MergeError):
        to_game_level(df)

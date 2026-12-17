import numpy as np
import pandas as pd
import pytest

from luxprediction.models.evaluate import calibration_table, compare, score
from luxprediction.models.split import split_by_season


def make_features(seasons: list[int], per_season: int = 10) -> pd.DataFrame:
    rows = [
        {"season": s, "game_id": f"{s}{i:04d}", "home_win": i % 2 == 0}
        for s in seasons
        for i in range(per_season)
    ]
    return pd.DataFrame(rows)


def test_splits_on_season_boundaries() -> None:
    features = make_features([2020, 2021, 2022, 2023, 2024])

    split = split_by_season(features, (2021, 2023))

    assert set(split.train["season"]) == {2020, 2021}
    assert set(split.validation["season"]) == {2022, 2023}
    assert set(split.test["season"]) == {2024}


def test_no_season_appears_in_two_splits() -> None:
    split = split_by_season(make_features([2020, 2021, 2022, 2023, 2024]), (2021, 2023))

    seasons = [set(f["season"]) for f in (split.train, split.validation, split.test)]
    assert not seasons[0] & seasons[1]
    assert not seasons[1] & seasons[2]
    assert not seasons[0] & seasons[2]


def test_every_game_lands_in_exactly_one_split() -> None:
    features = make_features([2020, 2021, 2022, 2023, 2024])

    split = split_by_season(features, (2021, 2023))

    total = len(split.train) + len(split.validation) + len(split.test)
    assert total == len(features)


def test_test_set_is_strictly_later_than_train() -> None:
    split = split_by_season(make_features([2020, 2021, 2022, 2023, 2024]), (2021, 2023))

    assert split.train["season"].max() < split.test["season"].min()


def test_rejects_overlapping_boundaries() -> None:
    with pytest.raises(ValueError, match="train must end before validation"):
        split_by_season(make_features([2020, 2021]), (2021, 2021))


def test_rejects_boundaries_that_empty_a_split() -> None:
    with pytest.raises(ValueError, match="leave a split empty"):
        split_by_season(make_features([2020, 2021, 2022]), (2021, 2030))


def test_perfect_forecast_scores_zero_loss() -> None:
    y = np.array([1, 0, 1, 0])
    p = np.array([0.999, 0.001, 0.999, 0.001])

    result = score(y, p)

    assert result.accuracy == 1.0
    assert result.log_loss < 0.01


def test_coin_flip_scores_the_expected_loss() -> None:
    y = np.array([1, 0, 1, 0])
    p = np.full(4, 0.5)

    assert score(y, p).log_loss == pytest.approx(0.6931, abs=1e-4)
    assert score(y, p).brier == 0.25


def test_compare_ranks_by_log_loss() -> None:
    y = np.array([1, 0, 1, 0])
    table = compare(
        {"bad": np.array([0.4, 0.6, 0.4, 0.6]), "good": np.array([0.9, 0.1, 0.9, 0.1])}, y
    )

    assert table.loc[0, "model"] == "good"


def test_calibration_table_pairs_predictions_with_outcomes() -> None:
    y = np.array([1] * 7 + [0] * 3)
    p = np.full(10, 0.7)

    table = calibration_table(y, p)

    assert len(table) == 1
    assert table.loc[0, "observed"] == 0.7
    assert table.loc[0, "gap"] == 0.0

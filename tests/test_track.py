from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from luxprediction.models.persist import ModelCard
from luxprediction.track import (
    fit_offset,
    latest_per_game,
    load_record,
    record,
    settle,
    track_calibration,
    track_drift,
    track_record,
)


def card(trained_at: str = "2026-12-17T17:32:49+00:00") -> ModelCard:
    return ModelCard(
        trained_at=trained_at, train_seasons="2010-2024", features=["elo_diff"], scores={}
    )


def slate(probabilities: list[float], game_ids: list[str] | None = None) -> pd.DataFrame:
    ids = game_ids or [f"002260{i:04d}" for i in range(len(probabilities))]
    return pd.DataFrame(
        {
            "game_id": ids,
            "game_date": pd.to_datetime(["2026-12-17"] * len(probabilities)),
            "home_team": ["BOS"] * len(probabilities),
            "away_team": ["LAL"] * len(probabilities),
            "home_win_probability": probabilities,
        }
    )


def outcomes(game_ids: list[str], wins: list[int]) -> pd.DataFrame:
    return pd.DataFrame({"game_id": game_ids, "home_win": wins})


def test_record_writes_a_readable_log(tmp_path: Path) -> None:
    path = record(slate([0.7, 0.4]), card(), tmp_path, made_at="2026-12-17T12:00:00+00:00")

    log = load_record(tmp_path)

    assert path.name == "predictions.csv"
    assert len(log) == 2
    assert list(log["home_win_probability"]) == [0.7, 0.4]
    assert log["model_trained_at"].unique().tolist() == [card().trained_at]


def test_record_appends_instead_of_overwriting(tmp_path: Path) -> None:
    record(slate([0.7]), card(), tmp_path, made_at="2026-12-15T12:00:00+00:00")
    record(slate([0.6]), card(), tmp_path, made_at="2026-12-17T12:00:00+00:00")

    log = load_record(tmp_path)

    assert len(log) == 2


def test_game_ids_keep_their_leading_zeros(tmp_path: Path) -> None:
    """A game id is a string; read back as a number it would lose its zeros
    and never match the history again."""
    record(slate([0.7], ["0022600381"]), card(), tmp_path, made_at="2026-12-17T12:00:00+00:00")

    assert load_record(tmp_path)["game_id"].iloc[0] == "0022600381"


def test_latest_per_game_keeps_the_newest_forecast(tmp_path: Path) -> None:
    record(slate([0.7], ["0022600381"]), card(), tmp_path, made_at="2026-12-15T12:00:00+00:00")
    record(slate([0.6], ["0022600381"]), card(), tmp_path, made_at="2026-12-17T12:00:00+00:00")

    newest = latest_per_game(load_record(tmp_path))

    assert len(newest) == 1
    assert newest["home_win_probability"].iloc[0] == 0.6


def test_settle_drops_games_that_have_not_been_played(tmp_path: Path) -> None:
    record(slate([0.7, 0.4], ["0022600381", "0022600382"]), card(), tmp_path)
    history = outcomes(["0022600381"], [1])

    settled = settle(load_record(tmp_path), history)

    assert list(settled["game_id"]) == ["0022600381"]


def test_settle_marks_hits_on_both_sides_of_the_line(tmp_path: Path) -> None:
    record(slate([0.7, 0.4], ["0022600381", "0022600382"]), card(), tmp_path)
    history = outcomes(["0022600381", "0022600382"], [1, 0])

    settled = settle(load_record(tmp_path), history).set_index("game_id")

    assert bool(settled.loc["0022600381", "hit"])  # favoured home, home won
    assert bool(settled.loc["0022600382", "hit"])  # favoured away, away won


def test_a_confident_miss_counts_as_a_miss(tmp_path: Path) -> None:
    record(slate([0.9], ["0022600381"]), card(), tmp_path)

    settled = settle(load_record(tmp_path), outcomes(["0022600381"], [0]))

    assert not bool(settled["hit"].iloc[0])


def test_track_record_scores_the_settled_predictions(tmp_path: Path) -> None:
    record(slate([0.9, 0.2, 0.6], ["1", "2", "3"]), card(), tmp_path)

    scores = track_record(settle(load_record(tmp_path), outcomes(["1", "2", "3"], [1, 0, 1])))

    assert scores.games == 3
    assert scores.accuracy == 1.0
    assert 0.0 < scores.log_loss < 0.5


def test_track_record_refuses_an_empty_record(tmp_path: Path) -> None:
    record(slate([0.7], ["0022600381"]), card(), tmp_path)

    with pytest.raises(ValueError, match="no settled predictions"):
        track_record(settle(load_record(tmp_path), outcomes(["0022600999"], [1])))


def test_calibration_covers_every_settled_prediction(tmp_path: Path) -> None:
    record(slate([0.9, 0.2, 0.6, 0.45], ["1", "2", "3", "4"]), card(), tmp_path)

    settled = settle(load_record(tmp_path), outcomes(["1", "2", "3", "4"], [1, 0, 1, 0]))

    assert int(track_calibration(settled)["games"].sum()) == 4


def test_load_record_says_so_when_nothing_was_ever_predicted(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="No prediction log"):
        load_record(tmp_path)


def settled_frame(probability: float, wins: int, losses: int) -> pd.DataFrame:
    total = wins + losses
    return pd.DataFrame(
        {
            "game_id": [str(i) for i in range(total)],
            "home_win_probability": [probability] * total,
            "home_win": [1] * wins + [0] * losses,
        }
    )


def test_fit_offset_recovers_a_shift_that_was_put_there() -> None:
    # 600 games predicted at 0.70 that actually came in at 0.60. The shift in
    # log-odds between those two rates is the answer the solver should find.
    expected = np.log(0.6 / 0.4) - np.log(0.7 / 0.3)

    offset, std_err = fit_offset(np.full(600, 0.70), np.array([1] * 360 + [0] * 240))

    assert offset == pytest.approx(expected, abs=1e-6)
    assert 0.0 < std_err < 0.2


def test_no_drift_leaves_the_offset_at_zero() -> None:
    drift = track_drift(settled_frame(0.60, wins=300, losses=200))

    assert drift.offset == pytest.approx(0.0, abs=1e-6)
    assert not drift.actionable


def test_a_large_and_certain_gap_is_worth_acting_on() -> None:
    # 1000 games predicted at 0.65 that came in at 0.50: far too big to be
    # sampling noise at this sample size.
    drift = track_drift(settled_frame(0.65, wins=500, losses=500))

    assert drift.offset < -0.5
    low, high = drift.interval
    assert high < 0
    assert drift.actionable


def test_the_same_gap_is_not_actionable_on_a_short_sample() -> None:
    """The gate is the point: a gap this size on 60 games is a coin flip.

    Recalibrating here would fit noise, which is exactly what the 2026-27
    backtest showed costs more than it earns.
    """
    drift = track_drift(settled_frame(0.65, wins=30, losses=30))

    assert drift.offset < -0.5
    assert not drift.actionable


def test_a_real_but_small_gap_is_not_worth_acting_on() -> None:
    """The 2026-27 season as it actually stood: 396 games, offset -0.24.

    The interval excludes zero, so a significance test would say to act. The
    payoff does not justify it, and the backtest agreed: the best honest
    correction earned 0.002 while costing up to 0.004 on an undrifted season.
    """
    drift = track_drift(settled_frame(0.561, wins=202, losses=194))

    low, high = drift.interval
    assert high < 0, "the gap really is distinguishable from zero"
    assert drift.expected_gain < 0.01
    assert not drift.actionable


def test_track_drift_refuses_an_empty_frame() -> None:
    with pytest.raises(ValueError, match="no settled predictions"):
        track_drift(settled_frame(0.6, wins=0, losses=0))

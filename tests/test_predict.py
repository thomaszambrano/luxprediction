from pathlib import Path

import pandas as pd
import pytest
from conftest import make_games

from luxprediction.features.build import to_game_level
from luxprediction.models.persist import ModelCard
from luxprediction.models.train import FEATURE_COLUMNS, fit
from luxprediction.predict import (
    ModelMismatchError,
    StaleHistoryError,
    check_history,
    check_model,
    forecast_and_record,
    format_slate,
    predict_games,
)
from luxprediction.track import RECORD_COLUMNS, load_record


def card(features: list[str]) -> ModelCard:
    return ModelCard(
        trained_at="2026-01-01T00:00:00+00:00",
        train_seasons="2010-2021",
        features=features,
        scores={},
    )


def history_and_slate() -> tuple[pd.DataFrame, pd.DataFrame]:
    # Both outcomes, so a model can actually be fitted on this history.
    played = to_game_level(make_games([(110, 100), (95, 105)] * 6, start="2026-11-01"))
    scheduled = pd.DataFrame(
        {
            "game_id": ["0022600999"],
            "game_date": [played["game_date"].max() + pd.Timedelta(days=2)],
            "season": [2023],
            "home_team": ["BOS"],
            "away_team": ["DAL"],
        }
    )
    return played, scheduled


def test_check_model_accepts_the_current_features() -> None:
    check_model(card(FEATURE_COLUMNS))


def test_check_model_rejects_a_model_trained_on_other_features() -> None:
    with pytest.raises(ModelMismatchError, match="different features"):
        check_model(card(["elo_diff"]))


def test_check_history_accepts_recent_games() -> None:
    history = to_game_level(make_games([(110, 100)] * 3, start="2026-12-01"))

    check_history(history, pd.Timestamp("2026-12-06"))


def test_check_history_rejects_a_stale_file() -> None:
    history = to_game_level(make_games([(110, 100)] * 3, start="2026-06-01"))

    with pytest.raises(StaleHistoryError, match="Re-run the pipeline"):
        check_history(history, pd.Timestamp("2026-12-17"))


def test_predictions_are_probabilities() -> None:
    history, scheduled = history_and_slate()
    model = fit(_trainable(history))

    predictions = predict_games(scheduled, history, model)

    assert len(predictions) == 1
    probability = float(predictions["home_win_probability"].iloc[0])
    assert 0.0 < probability < 1.0


def test_the_favourite_follows_the_probability() -> None:
    history, scheduled = history_and_slate()
    model = fit(_trainable(history))

    row = predict_games(scheduled, history, model).iloc[0]

    expected = "BOS" if float(row["home_win_probability"]) >= 0.5 else "DAL"
    assert row["favourite"] == expected
    assert row["matchup"] == "DAL @ BOS"


def test_predictions_carry_what_the_log_records() -> None:
    """The log is written straight from this frame, so every column it stores
    has to be here. A fixture-built slate would not have caught this."""
    history, scheduled = history_and_slate()
    model = fit(_trainable(history))

    predictions = predict_games(scheduled, history, model)

    assert set(RECORD_COLUMNS) - {"made_at", "model_trained_at"} <= set(predictions.columns)


def test_format_slate_renders_percentages() -> None:
    history, scheduled = history_and_slate()
    model = fit(_trainable(history))

    rendered = format_slate(predict_games(scheduled, history, model))

    assert "%" in rendered
    assert "DAL @ BOS" in rendered


def _trainable(history: pd.DataFrame) -> pd.DataFrame:
    """A minimal frame the model can be fitted on, for wiring tests only."""
    from luxprediction.features.elo import add_elo
    from luxprediction.features.rolling import build_features

    games = build_features(add_elo(history))
    for column in FEATURE_COLUMNS:
        games[column] = games[column].astype(float).fillna(0.0)

    return games


def test_forecasting_for_the_record_actually_writes_it(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The bug this guards: a scheduled run called forecast and logged nothing.

    forecast returns a frame and says nothing about storing it, so a caller
    that only wants the numbers looks identical to one that owes the log an
    entry. The daily job was the second kind and behaved like the first for a
    full run, reporting success the whole time.
    """
    history, scheduled = history_and_slate()
    predictions = predict_games(scheduled, history, fit(_trainable(history)))

    monkeypatch.setattr("luxprediction.predict.forecast", lambda **kwargs: predictions)
    monkeypatch.setattr("luxprediction.predict.load_card", lambda *a, **k: card(FEATURE_COLUMNS))

    returned = forecast_and_record(predictions_dir=tmp_path)

    assert (tmp_path / "predictions.csv").exists(), "forecasting for the record must record"
    assert len(load_record(tmp_path)) == len(returned)

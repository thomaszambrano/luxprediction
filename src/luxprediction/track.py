"""Keep a record of what was predicted, so it can be scored against reality.

A model's test score says how it did on games from the past. It says nothing
about whether today's forecasts are any good, and a model that has quietly
gone stale looks exactly like one that has not. The only way to tell is to
write predictions down before the games are played and settle them after.

Predictions are appended, never overwritten. A game predicted three days out
and again on game day leaves two rows, and the record shows both.
"""

import logging
from pathlib import Path

import pandas as pd

from luxprediction.models.evaluate import Scores, calibration_table, score
from luxprediction.models.persist import ModelCard, now

logger = logging.getLogger(__name__)

RECORD_COLUMNS = [
    "made_at",
    "game_id",
    "game_date",
    "home_team",
    "away_team",
    "home_win_probability",
    "model_trained_at",
]


def record(
    predictions: pd.DataFrame,
    card: ModelCard,
    predictions_dir: Path = Path("data/predictions"),
    made_at: str | None = None,
) -> Path:
    """Append predictions to the log, stamped with when and by which model.

    CSV rather than parquet: the log is small, and a record that has to be
    trusted months later should be readable without this code.
    """
    rows = predictions.copy()
    rows["made_at"] = made_at or now()
    rows["model_trained_at"] = card.trained_at
    rows["game_date"] = pd.to_datetime(rows["game_date"]).dt.date

    predictions_dir.mkdir(parents=True, exist_ok=True)
    path = predictions_dir / "predictions.csv"
    rows[RECORD_COLUMNS].to_csv(path, mode="a", header=not path.exists(), index=False)
    logger.info("Recorded %s predictions to %s", len(rows), path)

    return path


def load_record(predictions_dir: Path = Path("data/predictions")) -> pd.DataFrame:
    path = predictions_dir / "predictions.csv"
    if not path.exists():
        raise FileNotFoundError(f"No prediction log at {path}")

    log = pd.read_csv(path, dtype={"game_id": str})
    log["game_date"] = pd.to_datetime(log["game_date"])
    log["made_at"] = pd.to_datetime(log["made_at"], format="mixed", utc=True)

    return log


def latest_per_game(log: pd.DataFrame) -> pd.DataFrame:
    """The last prediction made for each game.

    A forecast made on game day knows more than one made a week out, so the
    newest is the one the model should be held to.
    """
    newest = log.sort_values("made_at").drop_duplicates("game_id", keep="last")

    return newest.reset_index(drop=True)


def settle(log: pd.DataFrame, history: pd.DataFrame) -> pd.DataFrame:
    """Attach the actual result to every prediction whose game has been played.

    Games still unplayed are dropped rather than counted, so a track record
    never silently treats a pending game as a miss.
    """
    results = history[["game_id", "home_win"]].drop_duplicates("game_id")
    settled = latest_per_game(log).merge(results, on="game_id", how="inner", validate="one_to_one")
    settled["hit"] = (settled["home_win_probability"] >= 0.5) == settled["home_win"].astype(bool)

    return settled


def track_record(settled: pd.DataFrame) -> Scores:
    if settled.empty:
        raise ValueError("no settled predictions to score yet")

    return score(
        settled["home_win"].astype(int).to_numpy(),
        settled["home_win_probability"].to_numpy(),
    )


def track_calibration(settled: pd.DataFrame, bins: int = 10) -> pd.DataFrame:
    return calibration_table(
        settled["home_win"].astype(int).to_numpy(),
        settled["home_win_probability"].to_numpy(),
        bins=bins,
    )

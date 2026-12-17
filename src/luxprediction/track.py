"""Keep a record of what was predicted, so it can be scored against reality.

A model's test score says how it did on games from the past. It says nothing
about whether today's forecasts are any good, and a model that has quietly
gone stale looks exactly like one that has not. The only way to tell is to
write predictions down before the games are played and settle them after.

Predictions are appended, never overwritten. A game predicted three days out
and again on game day leaves two rows, and the record shows both.
"""

import logging
from dataclasses import dataclass
from pathlib import Path

import numpy as np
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


MIN_GAMES_TO_JUDGE_DRIFT = 200

# The smallest log-loss gain worth retraining for. The model beats "always
# home" by 0.08 and Elo by 0.03, so a hundredth is about the smallest
# improvement that is visible next to those margins rather than lost in them.
MIN_GAIN_TO_ACT = 0.01


@dataclass(frozen=True)
class Drift:
    """How far the live base rate has moved from what the model expects.

    `offset` is the shift in log-odds that would best align the predictions
    with the results, fitted with the slope pinned at 1 so only the base rate
    moves. A negative offset means the model is predicting too many home wins.
    """

    games: int
    predicted: float
    observed: float
    offset: float
    std_err: float

    @property
    def interval(self) -> tuple[float, float]:
        """95% interval for the offset."""
        return (self.offset - 1.96 * self.std_err, self.offset + 1.96 * self.std_err)

    @property
    def expected_gain(self) -> float:
        """Log loss that correcting this drift would buy, at the cautious end.

        A shift of d in the log-odds is worth about d**2 * E[q(1-q)] / 2,
        which for probabilities in the range this model produces is roughly
        d**2 / 10. The offset is taken at whichever end of the interval sits
        nearest zero, so the number is the gain the data can actually support
        rather than the gain of the point estimate.
        """
        low, high = self.interval
        if low > 0:
            cautious = low
        elif high < 0:
            cautious = high
        else:
            return 0.0

        return 0.105 * cautious**2

    @property
    def actionable(self) -> bool:
        """Whether correcting this drift would pay for itself.

        Significance is not the test: on the 2026-27 season the offset was
        -0.241 with an interval that excluded zero, and the best honest
        correction still earned only 0.002 of log loss, while the same
        correction cost up to 0.004 on a season with no drift. The payoff of
        a base-rate shift grows with its square, so a gap can be real and
        still be worth less than the risk of chasing it. This gate asks for
        the gain, not the p-value.
        """
        return self.games >= MIN_GAMES_TO_JUDGE_DRIFT and self.expected_gain >= MIN_GAIN_TO_ACT


def fit_offset(probabilities: np.ndarray, outcomes: np.ndarray) -> tuple[float, float]:
    """Solve for the log-odds shift that best fits the outcomes, and its error.

    Newton on the score equation of a one-parameter logistic. The standard
    error comes from the Fisher information, which for this model is just the
    summed prediction variance, so no optimiser or extra dependency is needed.
    """
    clipped = np.clip(probabilities, 1e-9, 1 - 1e-9)
    log_odds = np.log(clipped / (1 - clipped))
    offset = 0.0
    for _ in range(50):
        fitted = 1 / (1 + np.exp(-(log_odds + offset)))
        information = float((fitted * (1 - fitted)).sum())
        if information < 1e-9:
            break
        step = float((outcomes - fitted).sum()) / information
        offset += step
        if abs(step) < 1e-10:
            break

    fitted = 1 / (1 + np.exp(-(log_odds + offset)))
    information = float((fitted * (1 - fitted)).sum())
    std_err = float("inf") if information < 1e-9 else float(1 / np.sqrt(information))

    return offset, std_err


def track_drift(settled: pd.DataFrame) -> Drift:
    """Measure drift on settled predictions without changing any of them.

    This is a thermometer, not a thermostat. It reports whether the live base
    rate has moved far enough to justify retraining; the decision stays with
    whoever reads it.
    """
    if settled.empty:
        raise ValueError("no settled predictions to measure drift on")

    probabilities = settled["home_win_probability"].to_numpy()
    outcomes = settled["home_win"].astype(int).to_numpy()
    offset, std_err = fit_offset(probabilities, outcomes)

    return Drift(
        games=len(settled),
        predicted=float(probabilities.mean()),
        observed=float(outcomes.mean()),
        offset=offset,
        std_err=std_err,
    )

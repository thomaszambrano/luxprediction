"""Scoring for probability forecasts.

Accuracy is reported but is not the target. The model outputs a probability,
so it is judged on log loss and the Brier score, and on whether the stated
probabilities match observed frequencies.
"""

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score


@dataclass(frozen=True)
class Scores:
    games: int
    log_loss: float
    brier: float
    accuracy: float
    roc_auc: float


def score(y_true: np.ndarray, y_prob: np.ndarray) -> Scores:
    return Scores(
        games=len(y_true),
        log_loss=round(float(log_loss(y_true, y_prob)), 4),
        brier=round(float(brier_score_loss(y_true, y_prob)), 4),
        accuracy=round(float(((y_prob > 0.5).astype(int) == y_true).mean()), 4),
        roc_auc=round(float(roc_auc_score(y_true, y_prob)), 4),
    )


def compare(named_predictions: dict[str, np.ndarray], y_true: np.ndarray) -> pd.DataFrame:
    rows = [{"model": name, **asdict(score(y_true, p))} for name, p in named_predictions.items()]

    return pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)


def calibration_table(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 10) -> pd.DataFrame:
    """Predicted probability against observed frequency, by bin.

    A well calibrated model puts ``predicted`` and ``observed`` close together
    in every row: when it says 70%, the home team should win about 70% of the
    time.
    """
    frame = pd.DataFrame({"y": y_true, "p": y_prob})
    edges = [i / bins for i in range(bins + 1)]
    frame["bin"] = pd.cut(frame["p"], edges, include_lowest=True)
    grouped = frame.groupby("bin", observed=True).agg(
        games=("y", "size"), predicted=("p", "mean"), observed=("y", "mean")
    )
    grouped["gap"] = grouped["predicted"] - grouped["observed"]

    return grouped.round(4).reset_index()

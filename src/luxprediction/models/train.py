"""Fit the win probability model."""

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Mostly home-minus-away differentials, to keep the feature count low
# relative to the number of training games.
FEATURE_COLUMNS = [
    "elo_diff",
    "net_rating_diff_10",
    "net_rating_diff_5",
    "rest_diff",
    "home_is_back_to_back",
    "away_is_back_to_back",
    "home_win_pct_10",
    "away_win_pct_10",
    "home_efg_pct_10",
    "away_efg_pct_10",
]

TARGET = "home_win"


def design_matrix(games: pd.DataFrame) -> pd.DataFrame:
    return games[FEATURE_COLUMNS].astype(float)


def target(games: pd.DataFrame) -> np.ndarray:
    return games[TARGET].astype(int).to_numpy()


def build_model() -> Pipeline:
    """Impute, scale, then fit.

    Early-season games have no full rolling window. Imputation sits inside
    the pipeline so the median is learned from the training seasons only and
    never from the data being scored.
    """
    return Pipeline(
        [
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("model", LogisticRegression(max_iter=1000)),
        ]
    )


def fit(train: pd.DataFrame) -> Pipeline:
    model = build_model()
    model.fit(design_matrix(train), target(train))

    return model


def predict(model: Pipeline, games: pd.DataFrame) -> np.ndarray:
    probabilities: np.ndarray = model.predict_proba(design_matrix(games))[:, 1]

    return probabilities


def coefficients(model: Pipeline) -> pd.DataFrame:
    """Standardised coefficients, largest effect first."""
    weights = model.named_steps["model"].coef_[0]
    frame = pd.DataFrame({"feature": FEATURE_COLUMNS, "coefficient": weights.round(4)})

    return frame.reindex(frame["coefficient"].abs().sort_values(ascending=False).index)

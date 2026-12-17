"""Chronological train/validation/test split.

Games are split by season, never at random. A random split would let the
model learn from games played after the ones it is scored on, which is not a
situation it will ever face in production.
"""

from dataclasses import dataclass

import pandas as pd

# Last season of train, then last season of validation. With seasons
# 2010-2025 ingested this leaves 13 seasons to train on, 2 to tune on, and
# the most recent completed season untouched until the model is final.
DEFAULT_BOUNDARIES = (2022, 2024)


@dataclass(frozen=True)
class Split:
    train: pd.DataFrame
    validation: pd.DataFrame
    test: pd.DataFrame

    def describe(self) -> pd.DataFrame:
        rows = [
            {
                "split": name,
                "seasons": f"{frame['season'].min()}-{frame['season'].max()}",
                "games": len(frame),
                "home_win_rate": round(frame["home_win"].mean(), 4),
            }
            for name, frame in (
                ("train", self.train),
                ("validation", self.validation),
                ("test", self.test),
            )
        ]

        return pd.DataFrame(rows)


def split_by_season(
    features: pd.DataFrame, boundaries: tuple[int, int] = DEFAULT_BOUNDARIES
) -> Split:
    last_train, last_validation = boundaries
    if last_train >= last_validation:
        raise ValueError(
            f"train must end before validation: got {last_train} and {last_validation}"
        )

    season = features["season"]
    split = Split(
        train=features[season <= last_train].copy(),
        validation=features[(season > last_train) & (season <= last_validation)].copy(),
        test=features[season > last_validation].copy(),
    )
    if any(len(frame) == 0 for frame in (split.train, split.validation, split.test)):
        raise ValueError(f"boundaries {boundaries} leave a split empty")

    return split

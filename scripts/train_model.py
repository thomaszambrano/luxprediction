"""Train the home win model, score it, and save it with its model card.

Run with: PYTHONPATH=src uv run python scripts/train_model.py
"""

import logging
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from luxprediction.models.baseline import always_home, elo_only
from luxprediction.models.evaluate import calibration_table, compare, score
from luxprediction.models.persist import ModelCard, now, save_model
from luxprediction.models.split import DEFAULT_BOUNDARIES, split_by_season
from luxprediction.models.train import FEATURE_COLUMNS, fit, predict, target

logger = logging.getLogger(__name__)


def main(
    features_path: Path = Path("data/processed/games_features.parquet"),
    boundaries: tuple[int, int] = DEFAULT_BOUNDARIES,
    through_season: int | None = None,
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    features = pd.read_parquet(features_path)
    # A season in progress has too few games per team for the rolling windows
    # to be filled, so it is never trained or scored on.
    last_complete = through_season if through_season is not None else boundaries[1] + 1
    features = features[features["season"] <= last_complete]
    split = split_by_season(features, boundaries)
    logger.info("%s\n", split.describe().to_string(index=False))

    # Tune and compare on validation; the test seasons stay untouched.
    tuning_model = fit(split.train)
    train_rate = float(split.train["home_win"].mean())
    validation_table = compare(
        {
            "always home": always_home(split.validation, train_rate),
            "elo only": elo_only(split.validation),
            "logistic": predict(tuning_model, split.validation),
        },
        target(split.validation),
    )
    logger.info("VALIDATION\n%s\n", validation_table.to_string(index=False))

    # Final model sees every season before the test seasons.
    development = pd.concat([split.train, split.validation], ignore_index=True)
    model = fit(development)
    y_test = target(split.test)
    probabilities = predict(model, split.test)

    test_table = compare(
        {
            "always home": always_home(split.test, float(development["home_win"].mean())),
            "elo only": elo_only(split.test),
            "logistic": probabilities,
        },
        y_test,
    )
    logger.info("TEST\n%s\n", test_table.to_string(index=False))
    logger.info(
        "CALIBRATION\n%s\n", calibration_table(y_test, probabilities).to_string(index=False)
    )

    card = ModelCard(
        trained_at=now(),
        train_seasons=f"{development['season'].min()}-{development['season'].max()}",
        features=FEATURE_COLUMNS,
        scores={"test": asdict(score(y_test, probabilities))},
    )
    path = save_model(model, card)
    logger.info("Saved model to %s", path)


if __name__ == "__main__":
    main()

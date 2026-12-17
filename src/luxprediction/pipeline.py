"""End-to-end data pipeline: raw parquet -> validated, modelling-ready features."""

import logging
from pathlib import Path

import pandas as pd

from luxprediction.data.clean import clean_games, load_raw, save_interim
from luxprediction.data.validate import validate_games
from luxprediction.features.build import save_features, to_game_level
from luxprediction.features.elo import add_elo
from luxprediction.features.rolling import build_features

logger = logging.getLogger(__name__)


class ValidationError(RuntimeError):
    """The cleaned data failed its invariants, so the pipeline stops."""


def run(
    raw_dir: Path = Path("data/raw"),
    interim_dir: Path = Path("data/interim"),
    processed_dir: Path = Path("data/processed"),
) -> pd.DataFrame:
    raw = load_raw(raw_dir)
    logger.info("Loaded %s raw team rows", f"{len(raw):,}")

    clean = clean_games(raw)
    problems = validate_games(clean)
    if problems:
        raise ValidationError("; ".join(problems))
    save_interim(clean, interim_dir)
    logger.info("Cleaned to %s team rows", f"{len(clean):,}")

    games = add_elo(to_game_level(clean))
    features = build_features(games)
    path = save_features(features, processed_dir)
    logger.info(
        "Wrote %s games with %s columns to %s", f"{len(features):,}", len(features.columns), path
    )

    return features

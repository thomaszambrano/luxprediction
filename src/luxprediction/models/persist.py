"""Save a fitted model together with what it needs to be trusted later.

A bare pickle is not enough: without the feature columns and the seasons it
was trained on, a stored model cannot be checked against the data it is
later asked to score.
"""

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib
from sklearn.pipeline import Pipeline


@dataclass(frozen=True)
class ModelCard:
    """What the model is, so a later caller can tell if it still applies."""

    trained_at: str
    train_seasons: str
    features: list[str]
    scores: dict[str, Any]


def save_model(
    model: Pipeline,
    card: ModelCard,
    models_dir: Path = Path("models"),
    name: str = "home_win",
) -> Path:
    models_dir.mkdir(parents=True, exist_ok=True)
    path = models_dir / f"{name}.joblib"
    joblib.dump(model, path)
    (models_dir / f"{name}.json").write_text(json.dumps(asdict(card), indent=2) + "\n")

    return path


def load_model(models_dir: Path = Path("models"), name: str = "home_win") -> Pipeline:
    model: Pipeline = joblib.load(models_dir / f"{name}.joblib")

    return model


def load_card(models_dir: Path = Path("models"), name: str = "home_win") -> ModelCard:
    payload = json.loads((models_dir / f"{name}.json").read_text())

    return ModelCard(**payload)


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")

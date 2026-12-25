"""Turn the saved model and the published schedule into win probabilities.

This is the only place where a stored model meets data it was not trained
on, so it is also where the checks live: the model's own feature list has to
match the one in use, and the history behind the features has to be recent
enough for those features to mean anything.
"""

import logging
from pathlib import Path

import pandas as pd
from sklearn.pipeline import Pipeline

from luxprediction.data.schedule import current_season, fetch_schedule, next_slate, slate
from luxprediction.features.build import to_game_level
from luxprediction.features.elo import add_elo
from luxprediction.features.upcoming import build_upcoming
from luxprediction.models.persist import ModelCard, load_card, load_model
from luxprediction.models.train import FEATURE_COLUMNS, predict
from luxprediction.track import record

logger = logging.getLogger(__name__)

# Rolling form describes a team's last games; if the newest game on file is
# older than this, the features no longer describe the team taking the court.
STALE_AFTER_DAYS = 7

OUTPUT_COLUMNS = [
    "game_date",
    "matchup",
    "home_win_probability",
    "favourite",
    "elo_diff",
    "home_games_played",
    "away_games_played",
]


class StaleHistoryError(RuntimeError):
    """The games on file are too old to describe the teams playing next."""


class ModelMismatchError(RuntimeError):
    """The stored model does not expect the features being handed to it."""


def load_history(interim_dir: Path = Path("data/interim")) -> pd.DataFrame:
    """Completed games, one row per game, with pre-game Elo attached.

    Rebuilt from the cleaned games rather than read from the processed
    features, so the serving path and the training path derive Elo the same
    way from the same source.
    """
    clean = pd.read_parquet(interim_dir / "games_clean.parquet")

    return add_elo(to_game_level(clean))


def check_model(card: ModelCard) -> None:
    if card.features != FEATURE_COLUMNS:
        raise ModelMismatchError(
            "the saved model was trained on different features; retrain it.\n"
            f"  saved:   {card.features}\n"
            f"  current: {FEATURE_COLUMNS}"
        )


def check_history(history: pd.DataFrame, playing_on: pd.Timestamp) -> None:
    newest = history["game_date"].max()
    gap = (playing_on - newest) / pd.Timedelta(days=1)
    if gap > STALE_AFTER_DAYS:
        raise StaleHistoryError(
            f"the newest game on file is {newest.date()}, {gap:.0f} days before "
            f"{playing_on.date()}. Re-run the pipeline to refresh the data."
        )


def predict_games(
    scheduled: pd.DataFrame,
    history: pd.DataFrame,
    model: Pipeline,
) -> pd.DataFrame:
    """Win probabilities for scheduled games, highest home chance first."""
    features = build_upcoming(scheduled, history)
    features["home_win_probability"] = predict(model, features).round(4)
    features["matchup"] = features["away_team"] + " @ " + features["home_team"]
    features["favourite"] = features["home_team"].where(
        features["home_win_probability"] >= 0.5, features["away_team"]
    )

    ordered = features.sort_values("home_win_probability", ascending=False)

    # Teams travel alongside the display columns: the prediction log stores
    # them, and "matchup" is for reading, not for joining on.
    kept = ["game_id", "home_team", "away_team", *OUTPUT_COLUMNS]

    return ordered[kept].reset_index(drop=True)


def forecast(
    on: str | pd.Timestamp | None = None,
    season: int | None = None,
    interim_dir: Path = Path("data/interim"),
    models_dir: Path = Path("models"),
) -> pd.DataFrame:
    """Predict a slate: the given date, or the next one with games left."""
    check_model(load_card(models_dir))

    season = season if season is not None else current_season()
    schedule = fetch_schedule(season)
    if on is None:
        games = next_slate(schedule)
    else:
        games = slate(schedule, on)
        if games.empty:
            raise ValueError(f"no unplayed games on {pd.Timestamp(on).date()} in {season}")

    history = load_history(interim_dir)
    check_history(history, games["game_date"].min())

    return predict_games(games, history, load_model(models_dir))


def forecast_and_record(
    on: str | pd.Timestamp | None = None,
    season: int | None = None,
    interim_dir: Path = Path("data/interim"),
    models_dir: Path = Path("models"),
    predictions_dir: Path = Path("data/predictions"),
) -> pd.DataFrame:
    """Forecast a slate and write it down, which is one action, not two.

    Keeping the two apart invited exactly the mistake it caused: a scheduled
    run called ``forecast`` alone and quietly threw every prediction away,
    so the log stopped growing while the job reported success. Anything that
    forecasts for the record goes through here.
    """
    predictions = forecast(on=on, season=season, interim_dir=interim_dir, models_dir=models_dir)
    record(predictions, load_card(models_dir), predictions_dir)

    return predictions


def format_slate(predictions: pd.DataFrame) -> str:
    table = predictions.copy()
    table["home_win_probability"] = (table["home_win_probability"] * 100).map("{:.1f}%".format)
    table["game_date"] = table["game_date"].dt.date
    table["elo_diff"] = table["elo_diff"].round(0).astype(int)

    return table[OUTPUT_COLUMNS].to_string(index=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    # Written down before tip-off, which is the only way the forecast can be
    # honestly scored once the games are played.
    predictions = forecast_and_record()
    print(format_slate(predictions))

    print("\nProbabilities are estimates from team-level data. Not betting advice.")

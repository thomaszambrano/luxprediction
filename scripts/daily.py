"""One run a day: refresh the data, settle what was played, predict what is next.

Everything here is already available as separate commands. The point of
bundling them is that a track record only means something if it is kept
without being remembered, and the gap between "can log predictions" and
"has been logging predictions since December" is a scheduler.

Run with: PYTHONPATH=src uv run python scripts/daily.py
"""

import logging
import sys
from pathlib import Path

from luxprediction import pipeline
from luxprediction.data.ingest import ingest_seasons, season_label
from luxprediction.data.schedule import current_season
from luxprediction.predict import forecast_and_record, format_slate
from luxprediction.track import load_record, settle, track_drift

logger = logging.getLogger(__name__)


def refresh(raw_dir: Path) -> None:
    """Re-fetch the season in progress. Finished seasons never change."""
    season = season_label(current_season())
    logger.info("Refreshing %s", season)
    ingest_seasons([season], raw_dir, overwrite=True)
    pipeline.run()


def report_settled(predictions_dir: Path, interim_dir: Path) -> None:
    """Score whatever has been played since the last run.

    A missing log is not a failure: the first run of all has nothing to
    settle, and the day's predictions still need to be made.
    """
    from luxprediction.predict import load_history

    try:
        log = load_record(predictions_dir)
    except FileNotFoundError:
        logger.info("No prediction log yet: nothing to settle.")
        return

    settled = settle(log, load_history(interim_dir))
    if settled.empty:
        logger.info("Nothing settled yet: %s predictions still pending.", len(log))
        return

    drift = track_drift(settled)
    low, high = drift.interval
    logger.info(
        "Settled %s predictions: %.1f%% on the 50%% line, drift %+.3f [%+.3f, %+.3f], act: %s",
        drift.games,
        100 * settled["hit"].mean(),
        drift.offset,
        low,
        high,
        drift.actionable,
    )


def main(
    raw_dir: Path = Path("data/raw"),
    interim_dir: Path = Path("data/interim"),
    predictions_dir: Path = Path("data/predictions"),
) -> int:
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s", stream=sys.stdout
    )

    refresh(raw_dir)
    report_settled(predictions_dir, interim_dir)

    # A day with no games is normal, not an error: the All-Star break and the
    # end of the season both look like this, and so does any Monday in July.
    try:
        predictions = forecast_and_record(interim_dir=interim_dir, predictions_dir=predictions_dir)
    except ValueError as problem:
        logger.info("No slate to predict: %s", problem)
        return 0

    logger.info("Next slate:\n%s", format_slate(predictions))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Score the predictions already made against what actually happened.

Run with: PYTHONPATH=src uv run python scripts/track_record.py
"""

import logging
from pathlib import Path

from luxprediction.models.baseline import always_home, elo_only
from luxprediction.models.evaluate import compare
from luxprediction.predict import load_history
from luxprediction.track import load_record, settle, track_calibration, track_drift

logger = logging.getLogger(__name__)


def main(
    predictions_dir: Path = Path("data/predictions"),
    interim_dir: Path = Path("data/interim"),
) -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")

    log = load_record(predictions_dir)
    history = load_history(interim_dir)
    settled = settle(log, history)

    pending = len(log["game_id"].unique()) - len(settled)
    logger.info("%s predictions settled, %s still unplayed\n", len(settled), pending)
    if settled.empty:
        logger.info("Nothing to score yet: come back once the games have been played.")
        return

    # Held to the same baselines as the test seasons, so a drift in live
    # performance shows up as a drift against them and not just in isolation.
    outcomes = history.set_index("game_id").loc[settled["game_id"]].reset_index()
    table = compare(
        {
            "always home": always_home(outcomes, float(history["home_win"].mean())),
            "elo only": elo_only(outcomes),
            "logistic (live)": settled["home_win_probability"].to_numpy(),
        },
        settled["home_win"].astype(int).to_numpy(),
    )
    logger.info("LIVE TRACK RECORD\n%s\n", table.to_string(index=False))
    logger.info("CALIBRATION\n%s\n", track_calibration(settled).to_string(index=False))

    drift = track_drift(settled)
    low, high = drift.interval
    logger.info(
        "DRIFT\n  predicted %.3f  observed %.3f  offset %+.3f  95%% interval [%+.3f, %+.3f]"
        "\n  correcting it would earn at most %.4f of log loss",
        drift.predicted,
        drift.observed,
        drift.offset,
        low,
        high,
        drift.expected_gain,
    )
    if drift.actionable:
        logger.info("  Worth retraining or recalibrating.\n")
    else:
        logger.info("  Not worth acting on: leave the model alone.\n")

    first, last = settled["game_date"].min().date(), settled["game_date"].max().date()
    logger.info("Covering games from %s to %s.", first, last)
    logger.info("Hit rate on the 50%% line: %.1f%%", 100 * settled["hit"].mean())


if __name__ == "__main__":
    main()

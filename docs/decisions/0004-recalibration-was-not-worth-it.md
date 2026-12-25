# 4. Recalibrating for the shrinking home advantage was not worth it

Date: 2026-12-17

## Status

Accepted.

## Context

Replaying the 2026-27 season through the serving path gave a log loss of
0.6421 over 396 games, against 0.6050 on the test season. The calibration
table showed the model over-predicting home wins by 6-10 points between 40%
and 80%, and the live home win rate was 0.510 against 0.581 in training.

The obvious reading was that the model had gone stale and needed to be
recalibrated for a flatter league. The README said as much.

## What was tried

Eleven variants were fitted and compared on the **validation** seasons
(2023-24, 2,640 games), which is where method selection belongs:

- recency weighting of the training games, with half-lives of 2, 3, 5 and 8
  seasons, passed as sample weights through the pipeline;
- truncating training to the last 3, 5 and 8 seasons;
- adding a leak-free league-wide home win rate over the previous 200, 500 and
  1000 games, shifted so a game can never see its own result.

Every variant landed between 0.6088 and 0.6097 against a baseline of 0.6092.
A spread of 0.0009 over 2,640 games is noise.

A second family was then backtested day by day over both the test and live
seasons: an online intercept correction, Platt scaling with the slope pinned
at 1, fitted on the most recent 100 to 800 settled games and applied to the
next slate. Each day's correction used only games played strictly earlier, so
the backtest is honest.

## Why nothing worked

Measuring the gap season by season explains it:

| season | role | games | predicted | observed | gap |
| --- | --- | --- | --- | --- | --- |
| 2023 | validation | 1,319 | 0.556 | 0.547 | +0.009 |
| 2024 | validation | 1,321 | 0.562 | 0.545 | +0.017 |
| 2025 | test | 1,322 | 0.561 | 0.555 | +0.006 |
| 2026 | live | 396 | 0.561 | 0.510 | +0.051 |

Validation is already calibrated. There was no drift there to select a
remedy against, and no amount of searching will find a cure for a disease the
selection set does not have. Tuning on the live season instead would make the
live number meaningless, which is the one number the project exists to keep
honest.

The online correction confirmed it from the other side: on the test season,
which has no drift, it **cost** between 0.0013 and 0.0042 of log loss; on the
live season it earned at most 0.0023, and the best window size differed
between the two.

Finally, the ceiling was measured directly. Fitting the single best intercept
while looking at the live season's results -- cheating by construction -- gives
an offset of -0.241 and a log loss of 0.6360, a gain of **0.0061**. That is
the most this entire family of corrections could ever be worth on this
sample, and the honest version captures a third of it.

The drop is also not as solid as it looks. Home teams won 202 of 396. Against
the training rate of 0.581 that is significant (p = 0.005), but against the
test season's 0.555 it is not (p = 0.077), and roughly 900 games of the
season remain unplayed.

## Decision

**Do not recalibrate.** The model ships unchanged.

Ship the instrument instead: `track_drift` reports the fitted offset, its 95%
interval and the log loss that correcting it would earn, and
`scripts/track_record.py` prints it next to the live track record.

The gate is the payoff, not the p-value. On the live season the interval
excludes zero, so a significance test would say to act, while the backtest
says acting earns 0.002 and risks 0.004. A base-rate shift of `d` in the
log-odds is worth about `0.105 * d**2`, so a gap can be real and still be
worth less than the risk of chasing it. `Drift.actionable` therefore asks for
at least 200 settled games and an expected gain of 0.01, measured at
whichever end of the interval sits nearest zero.

## Consequences

- The live season keeps its meaning: nothing has been tuned against it.
- The drift monitor reports `actionable: False` on the live season today, in
  agreement with the backtest.
- If the flat home rate is a real regime change rather than a fluctuation, it
  will keep accumulating games and the monitor will say so. Retraining then
  is a decision made on evidence, not on the first 396 games of a season.
- A negative result is recorded rather than discarded, so the next person to
  notice the calibration gap does not repeat the sweep.

## Follow-up, 2026-12-25

Nine days and 57 games later the monitor was checked again. The live season
now stands at 453 games, a log loss of 0.6435 and a home win rate of 0.503.
The fitted offset has firmed up from -0.241 to -0.267 and its interval,
[-0.467, -0.067], now sits entirely below zero.

The expected gain is still 0.0005, so `actionable` remains false. This is the
behaviour the decision predicted: the gap is becoming more certain without
becoming more valuable, because the payoff grows with the square of the
offset and the offset is barely moving. Nothing was changed.

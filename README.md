# LuxPrediction

Predicts the probability that the home team wins an NBA game.

The model outputs a calibrated probability, not a pick. When it says 70%, the
home team wins about 70% of the time.

> Statistics courtesy of [NBA.com](https://www.nba.com/stats). This is a
> private, non-commercial project. It is not affiliated with or endorsed by
> the NBA, and it is not a betting tool. No NBA data is distributed in this
> repository; see [Data and attribution](#data-and-attribution).

## Results

Trained on the 2010-11 through 2024-25 seasons and scored once on the most
recent completed season it had never seen, 2025-26 (1,322 games):

| model | log loss | Brier | accuracy | ROC AUC |
|---|---|---|---|---|
| **logistic regression** | **0.6050** | **0.2084** | **68.2%** | **0.727** |
| Elo alone | 0.6229 | 0.2158 | 65.5% | 0.718 |
| always pick the home team | 0.6879 | 0.2474 | 55.5% | 0.500 |

Log loss is the headline, not accuracy: the model is a probability forecast,
and accuracy throws away everything except which side of 50% a prediction
fell on. Always picking the home team already gets 55% in the NBA, which is
why accuracy alone flatters a model that has learned nothing.

## How it works

1. **Ingest** — game logs per season from the NBA stats API.
2. **Clean** — drop preseason, corrupt and incomplete games; derive which
   team was at home.
3. **Validate** — refuse to go further if the invariants fail (two rows per
   game, exactly one home team, no zero-minute games).
4. **Features** — one row per game with pre-game form only: Elo rating, rest
   days, back-to-backs, and rolling win rate, net rating and eFG% over the
   last 5 and 10 games.
5. **Model** — logistic regression, with imputation and scaling fit on the
   training seasons alone.
6. **Predict** — the published schedule supplies games that have not been
   played; the same feature code builds their rows from completed games
   alone.

The serving path was checked against the training path on a real 15-game
slate: all ten model features matched exactly. Without that, the model would
be scored on a feature distribution it never saw.

### No leakage

Every feature answers "what did we know the moment before tip-off". Rolling
windows are shifted by one game within team and season, and Elo records a
team's rating on the row before applying that game's result. This is enforced
by tests, and audited against the real data by recomputing feature values
from raw team history: 3,154 values checked, zero mismatches.

The train/validation/test split is chronological, never random. A random
split would let the model learn from games played after the ones it is
scored on, which is not a situation it will ever face.

## Usage

```bash
uv sync --dev

# Download raw season data (skips seasons already on disk).
uv run python -c "from luxprediction.data.ingest import ingest_seasons, season_range; \
    from pathlib import Path; \
    ingest_seasons(season_range(2010, 2025), Path('data/raw'))"

# Raw -> clean -> validated -> features.
uv run luxprediction

# Train, score against both baselines, save the model and its card.
uv run python scripts/train_model.py

# Predict the next slate of scheduled games.
uv run luxprediction-predict
```

```
 game_date   matchup home_win_probability favourite  elo_diff
2026-12-17 DAL @ PHI                66.5%       PHI        83
2026-12-17 ATL @ DEN                58.6%       DEN        16
2026-12-17 POR @ IND                48.9%       POR      -118
```

Every prediction is appended to `data/predictions/predictions.csv` before the
games are played, stamped with the time and the model that made it. Once they
have been played, settle them against the results:

```bash
uv run python scripts/track_record.py
```

A test score says how a model did on the past. Only a log written before
tip-off can say whether it is still working now.

One command does the whole round, and a scheduler runs it every morning at
08:00 local, hours before the earliest tip-off of any day:

```bash
uv run python scripts/daily.py
cp deploy/com.luxprediction.daily.plist ~/Library/LaunchAgents/   # see the file's header
```

It runs locally rather than in CI deliberately: the NBA's stats endpoints
routinely refuse datacentre addresses, and a scheduled job that is silently
blocked is worse than having none.

That report includes a drift check: the shift in log-odds that would best fit
the results so far, its 95% interval, and the log loss that correcting it
would actually earn. It gates on the payoff rather than on significance,
because a base-rate gap can be real and still be worth less than the risk of
chasing it -- which is exactly what happened on the 2026-27 season, and why
no recalibration was shipped.

Predicting refuses rather than guesses in two cases: if the saved model's
feature list no longer matches the code, and if the newest game on disk is
more than a week older than the games being predicted, which would mean the
rolling form describes teams as they were, not as they are.

## Limitations

- **No roster information.** Injuries, rest decisions and trades are invisible
  to the model. A team missing its best player looks exactly like a healthy
  one.
- **Team-level only.** Player-level modelling, point spreads and over/under
  totals are out of scope.
- **Cold starts.** The first few games of a season have no rolling window, so
  predictions there lean almost entirely on a mean-reverted Elo rating.
- **Home advantage is shrinking.** It has drifted down over the ingested
  seasons, from 0.581 across the training seasons to 0.555 in the test
  season, so the model slightly over-predicts home wins on recent data.
- **One test season.** The headline numbers come from 1,322 games. That is
  enough to separate the model from both baselines, but not enough to read
  small differences between model variants.
- **It is doing worse right now than on the test season.** Replaying the
  2026-27 season to date gives a log loss of 0.6435 over 453 games, against
  0.6050 on the test season. It still beats Elo alone (0.6733) and
  always-home (0.7030) by a clear margin, but the calibration table shows it
  over-predicting home wins by 6-11 points between 40% and 80%. The home win
  rate so far this season is 0.503, and the model has never been trained on a
  season anywhere near that flat.
- **The obvious fix for that does not work, and was not shipped.** Recency
  weighting, truncated training windows, a league-rate feature and an online
  intercept correction were all tried. None beat the baseline on the
  validation seasons, because those seasons are already calibrated and so
  contain no drift to select a remedy against. Fitting the best possible
  intercept while looking at the live results -- cheating -- earns 0.0061 of
  log loss, which is the ceiling for the whole family; the honest version
  earns 0.0023 on the live season while costing up to 0.0042 on the test
  season. See [ADR 0004](docs/decisions/0004-recalibration-was-not-worth-it.md).
- **Unofficial data source.** The NBA stats API is not a supported public API.
  It is rate limited and can change without notice.

## Data and attribution

**Statistics courtesy of [NBA.com](https://www.nba.com/stats).** They are
retrieved through the unofficial
[`nba_api`](https://github.com/swar/nba_api) client, and their use here is
private and non-commercial.

The few league-wide rates quoted in this README, such as the home win rate
per season, are the only NBA statistics published here, and they carry the
attribution above. This project presents no database of comprehensive,
regularly updated statistics, uses no play-by-play data, and carries no
sponsorship.

No NBA data is committed to this repository. `data/` is ignored by git, and
cloning gets you the code that fetches the data, not the data itself. That is
deliberate: the [NBA.com Terms of Use](https://www.nba.com/termsofuse) reserve
the right to reproduce, republish and distribute NBA statistics, and restrict
their use to private, non-commercial purposes. The same terms rule out any use
connected to gambling or fantasy games.

Run it yourself and the stats land on your machine under your own reading of
those terms. See [ADR 0003](docs/decisions/0003-data-source-terms.md).

## Not betting advice

This is a learning project in applied ML engineering. It is not a betting
tool, its probabilities carry no edge over any market, and it should not be
used to decide where to put money.

## License

The code is MIT licensed; see [LICENSE](LICENSE). The license covers this
repository's code only. It says nothing about NBA statistics fetched by it,
which stay subject to NBA.com's terms.

## Development

```bash
uv run ruff check .          # lint
uv run mypy src tests        # strict type check
uv run pytest                # tests
```

Design decisions are recorded in [`docs/decisions/`](docs/decisions/).

### A note for macOS and iCloud

Keep this repository out of an iCloud-synced folder such as `~/Documents`.
iCloud sets the macOS `UF_HIDDEN` flag on the editable install's `.pth` file,
and CPython 3.12.12 and later deliberately skip hidden `.pth` files, so
`src/` never enters `sys.path` and `import luxprediction` fails. `chflags
nohidden` does not stick, because the flag returns on the next install.

Inside an iCloud folder, the test suite still works through pytest's
`pythonpath` setting, but scripts need `PYTHONPATH=src` or
`uv run --no-editable`. See [ADR 0002](docs/decisions/0002-environment-constraints.md).

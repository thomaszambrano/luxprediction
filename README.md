# LuxPrediction

Predicts the probability that the home team wins an NBA game.

The model outputs a calibrated probability, not a pick. When it says 70%, the
home team wins about 70% of the time.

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
- **Unofficial data source.** The NBA stats API is not a supported public API.
  It is rate limited and can change without notice.

## Not betting advice

This is a learning project in applied ML engineering. It is not a betting
tool, its probabilities carry no edge over any market, and it should not be
used to decide where to put money.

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

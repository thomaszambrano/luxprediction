"""Elo ratings, carried forward game by game.

The rating attached to a game is always the rating as it stood *before* that
game was played, so the feature is leakage-free by construction: the walk
records the current rating, then applies the result.
"""

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class EloConfig:
    """Tuning knobs, at values commonly used for the NBA.

    ``home_advantage`` is expressed in rating points and is roughly what the
    league's long-run home win rate implies. ``mean_reversion`` is the share
    of a team's rating pulled back toward the mean between seasons, which
    stands in for roster turnover.
    """

    k: float = 20.0
    home_advantage: float = 100.0
    mean_reversion: float = 0.25
    initial: float = 1500.0


@dataclass(frozen=True)
class Replay:
    """The result of walking a set of games in order."""

    home_pre: np.ndarray
    away_pre: np.ndarray
    expected: np.ndarray
    final: dict[str, float]


def expected_home_win(home_elo: float, away_elo: float, config: EloConfig) -> float:
    """Win probability for the home team under the logistic Elo curve."""
    edge = home_elo + config.home_advantage - away_elo

    return float(1.0 / (1.0 + 10.0 ** (-edge / 400.0)))


def replay(games: pd.DataFrame, config: EloConfig | None = None) -> Replay:
    """Walk ``games`` in order, recording pre-game ratings and the final table.

    Expects chronological order, as produced by ``to_game_level``.
    """
    config = config or EloConfig()

    home_teams = games["home_team"].to_numpy()
    away_teams = games["away_team"].to_numpy()
    seasons = games["season"].to_numpy()
    home_won = games["home_win"].to_numpy()

    ratings: dict[str, float] = {}
    last_season: dict[str, int] = {}
    home_pre = np.empty(len(games))
    away_pre = np.empty(len(games))
    expected = np.empty(len(games))

    for i in range(len(games)):
        season = int(seasons[i])
        for team in (home_teams[i], away_teams[i]):
            if team not in ratings:
                ratings[team] = config.initial
            elif last_season[team] != season:
                # Between seasons, pull ratings back toward the mean.
                ratings[team] += config.mean_reversion * (config.initial - ratings[team])
            last_season[team] = season

        home_pre[i] = ratings[home_teams[i]]
        away_pre[i] = ratings[away_teams[i]]
        probability = expected_home_win(home_pre[i], away_pre[i], config)
        expected[i] = probability

        # Update only after the pre-game ratings are recorded.
        surprise = config.k * (float(home_won[i]) - probability)
        ratings[home_teams[i]] += surprise
        ratings[away_teams[i]] -= surprise

    return Replay(home_pre=home_pre, away_pre=away_pre, expected=expected, final=ratings)


def add_elo(games: pd.DataFrame, config: EloConfig | None = None) -> pd.DataFrame:
    """Attach pre-game Elo ratings and the Elo win probability to each game."""
    walk = replay(games, config)

    result = games.copy()
    result["home_elo_pre"] = walk.home_pre
    result["away_elo_pre"] = walk.away_pre
    result["elo_diff"] = walk.home_pre - walk.away_pre
    result["elo_expected_home_win"] = walk.expected

    return result


def current_ratings(games: pd.DataFrame, config: EloConfig | None = None) -> dict[str, float]:
    """Every team's rating after the last game in ``games``.

    This is what a forecast for an unplayed game needs: the rating each team
    carries now, not the rating it carried before some past game.
    """
    return replay(games, config).final

"""Baselines the model has to beat before it is worth anything.

Always picking the home team is the floor: the NBA's home win rate makes it
look deceptively strong on accuracy. Elo is the real bar, because it needs
nothing but the sequence of results.
"""

import numpy as np
import pandas as pd


def always_home(games: pd.DataFrame, home_win_rate: float) -> np.ndarray:
    """Predict the same probability for every game.

    ``home_win_rate`` must come from the training seasons only.
    """
    return np.full(len(games), home_win_rate)


def elo_only(games: pd.DataFrame) -> np.ndarray:
    """The Elo win probability, used directly as a forecast."""
    return games["elo_expected_home_win"].to_numpy()

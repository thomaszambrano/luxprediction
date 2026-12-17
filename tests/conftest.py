import pandas as pd

from luxprediction.data.clean import clean_games

# Plausible box score values, as (home, away). Only PTS drives the target;
# the rest exist so fixtures match the real nba_api schema.
_BOX_SCORE: dict[str, tuple[float, float]] = {
    "FGM": (40, 38),
    "FGA": (85, 84),
    "FG_PCT": (0.471, 0.452),
    "FG3M": (12, 10),
    "FG3A": (33, 31),
    "FG3_PCT": (0.364, 0.323),
    "FTM": (18, 14),
    "FTA": (22, 18),
    "FT_PCT": (0.818, 0.778),
    "OREB": (9, 11),
    "DREB": (35, 32),
    "REB": (44, 43),
    "AST": (25, 22),
    "STL": (7, 6),
    "BLK": (5, 4),
    "TOV": (12, 14),
    "PF": (18, 20),
}


def make_game(
    game_id: str = "0022300001",
    season_id: str = "22023",
    home: str = "BOS",
    away: str = "DAL",
    pts: tuple[int, int] = (110, 100),
) -> pd.DataFrame:
    columns: dict[str, list[object]] = {
        "SEASON_ID": [season_id, season_id],
        "GAME_ID": [game_id, game_id],
        "GAME_DATE": ["2024-01-15", "2024-01-15"],
        "TEAM_ID": [1610612738, 1610612742],
        "TEAM_ABBREVIATION": [home, away],
        "MATCHUP": [f"{home} vs. {away}", f"{away} @ {home}"],
        "WL": ["W" if pts[0] > pts[1] else "L", "W" if pts[1] > pts[0] else "L"],
        "PTS": [pts[0], pts[1]],
        "MIN": [240, 240],
        "PLUS_MINUS": [pts[0] - pts[1], pts[1] - pts[0]],
    }
    columns.update({stat: [h, a] for stat, (h, a) in _BOX_SCORE.items()})

    return pd.DataFrame(columns)


def make_clean_game(
    game_id: str = "0022300001",
    season_id: str = "22023",
    home: str = "BOS",
    away: str = "DAL",
    pts: tuple[int, int] = (110, 100),
) -> pd.DataFrame:
    """A frame that already passed cleaning, for tests to corrupt deliberately."""
    return clean_games(make_game(game_id, season_id, home, away, pts))

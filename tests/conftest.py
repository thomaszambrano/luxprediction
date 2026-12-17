import pandas as pd

from luxprediction.data.clean import clean_games


def make_game(
    game_id: str = "0022300001",
    season_id: str = "22023",
    home: str = "BOS",
    away: str = "DAL",
    pts: tuple[int, int] = (110, 100),
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "SEASON_ID": [season_id, season_id],
            "GAME_ID": [game_id, game_id],
            "GAME_DATE": ["2024-01-15", "2024-01-15"],
            "TEAM_ABBREVIATION": [home, away],
            "MATCHUP": [f"{home} vs. {away}", f"{away} @ {home}"],
            "PTS": [pts[0], pts[1]],
            "MIN": [240, 240],
        }
    )


def make_clean_game(
    game_id: str = "0022300001",
    season_id: str = "22023",
    home: str = "BOS",
    away: str = "DAL",
    pts: tuple[int, int] = (110, 100),
) -> pd.DataFrame:
    """A frame that already passed cleaning, for tests to corrupt deliberately."""
    return clean_games(make_game(game_id, season_id, home, away, pts))

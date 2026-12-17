"""Team form features, computed strictly from games played before each game.

Every feature here answers "what did we know about this team the moment
before tip-off". Nothing in a team's own game may enter its own feature row,
so every rolling window is shifted by one game within team and season.
"""

import pandas as pd

# Per-team box score columns carried into the long view.
_SIDE_STATS = [
    "pts",
    "fgm",
    "fga",
    "fg3m",
    "fg3a",
    "ftm",
    "fta",
    "oreb",
    "dreb",
    "reb",
    "ast",
    "stl",
    "blk",
    "tov",
    "pf",
]

DEFAULT_WINDOWS = (5, 10)


def to_team_games(games: pd.DataFrame) -> pd.DataFrame:
    """Explode one row per game into one row per team per game, chronological."""
    frames = []
    for side, other in (("home", "away"), ("away", "home")):
        frame = pd.DataFrame(
            {
                "game_id": games["game_id"],
                "game_date": games["game_date"],
                "season": games["season"],
                "team": games[f"{side}_team"],
                "opponent": games[f"{other}_team"],
                "is_home": side == "home",
                "pts_against": games[f"{other}_pts"],
                "won": games["home_win"] if side == "home" else ~games["home_win"],
            }
        )
        for stat in _SIDE_STATS:
            frame[stat] = games[f"{side}_{stat}"]
        frames.append(frame)

    combined = pd.concat(frames, ignore_index=True)

    return combined.sort_values(["team", "game_date", "game_id"]).reset_index(drop=True)


def add_rest(team_games: pd.DataFrame) -> pd.DataFrame:
    """Days since the team's previous game in the same season."""
    df = team_games.copy()
    by_team_season = df.groupby(["team", "season"], sort=False)

    previous_date = by_team_season["game_date"].shift(1)
    df["rest_days"] = (df["game_date"] - previous_date).dt.days
    df["is_back_to_back"] = df["rest_days"] == 1
    df["games_played"] = by_team_season.cumcount()

    return df


def add_form(team_games: pd.DataFrame, windows: tuple[int, ...] = DEFAULT_WINDOWS) -> pd.DataFrame:
    """Rolling form over the previous ``n`` games, within team and season."""
    df = team_games.copy()
    by_team_season = df.groupby(["team", "season"], sort=False)

    # shift(1) first: a game must never see its own result.
    prior = {
        column: by_team_season[column].shift(1)
        for column in ("won", "pts", "pts_against", "fgm", "fg3m", "fga")
    }
    groups = df.groupby(["team", "season"], sort=False).ngroup()

    for n in windows:

        def roll(series: pd.Series, n: int = n) -> pd.Series:
            return (
                series.groupby(groups)
                .rolling(n, min_periods=n)
                .mean()
                .reset_index(level=0, drop=True)
            )

        df[f"win_pct_{n}"] = roll(prior["won"].astype(float))
        df[f"pts_for_avg_{n}"] = roll(prior["pts"].astype(float))
        df[f"pts_against_avg_{n}"] = roll(prior["pts_against"].astype(float))
        df[f"net_rating_{n}"] = df[f"pts_for_avg_{n}"] - df[f"pts_against_avg_{n}"]

        # Rates are rebuilt from summed makes and attempts, never averaged per game.
        def total(series: pd.Series, n: int = n) -> pd.Series:
            return (
                series.groupby(groups)
                .rolling(n, min_periods=n)
                .sum()
                .reset_index(level=0, drop=True)
            )

        made = total(prior["fgm"].astype(float)) + 0.5 * total(prior["fg3m"].astype(float))
        df[f"efg_pct_{n}"] = made / total(prior["fga"].astype(float))

    return df


def form_columns(windows: tuple[int, ...] = DEFAULT_WINDOWS) -> list[str]:
    """The team-form columns that get attached to each side of a game."""
    columns = ["rest_days", "is_back_to_back", "games_played"]
    for n in windows:
        columns += [
            f"win_pct_{n}",
            f"pts_for_avg_{n}",
            f"pts_against_avg_{n}",
            f"net_rating_{n}",
            f"efg_pct_{n}",
        ]

    return columns


def attach_form(
    games: pd.DataFrame,
    team_games: pd.DataFrame,
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
) -> pd.DataFrame:
    """Join each team's pre-game form onto the game-level frame."""
    columns = form_columns(windows)
    result = games

    for side in ("home", "away"):
        side_form = team_games.loc[
            team_games["is_home"] == (side == "home"), ["game_id", *columns]
        ].rename(columns={c: f"{side}_{c}" for c in columns})
        result = result.merge(side_form, on="game_id", how="left", validate="one_to_one")

    for n in windows:
        result[f"net_rating_diff_{n}"] = (
            result[f"home_net_rating_{n}"] - result[f"away_net_rating_{n}"]
        )
    result["rest_diff"] = result["home_rest_days"] - result["away_rest_days"]

    return result


def build_features(games: pd.DataFrame, windows: tuple[int, ...] = DEFAULT_WINDOWS) -> pd.DataFrame:
    """Full pre-game feature frame for a game-level input."""
    team_games = add_form(add_rest(to_team_games(games)), windows)

    return attach_form(games, team_games, windows)

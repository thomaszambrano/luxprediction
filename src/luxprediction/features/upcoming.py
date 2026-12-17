"""Features for games that have not been played yet.

Training features answer "what did we know before this game". For a
scheduled game the same question has a different shape: the window must
cover a team's last completed games, and there is no result to shift out of
the way. These functions read a team's state as it stands now, so a forecast
uses exactly the information a forecaster would have had at tip-off.
"""

import pandas as pd

from luxprediction.features.elo import EloConfig, current_ratings, expected_home_win
from luxprediction.features.rolling import DEFAULT_WINDOWS, to_team_games

# The columns a scheduled game must carry before features can be built.
SCHEDULE_COLUMNS = ["game_id", "game_date", "season", "home_team", "away_team"]


def form_fields(windows: tuple[int, ...]) -> list[str]:
    return [
        f"{stat}_{n}"
        for n in windows
        for stat in ("win_pct", "pts_for_avg", "pts_against_avg", "net_rating", "efg_pct")
    ]


def current_form(
    history: pd.DataFrame, season: int, windows: tuple[int, ...] = DEFAULT_WINDOWS
) -> pd.DataFrame:
    """One row per team describing its form after its last completed game.

    Only games from ``season`` count, which matches how training-time windows
    reset between seasons. A team with fewer than ``n`` games played gets a
    null window, exactly as ``min_periods`` produces during training.
    """
    team_games = to_team_games(history[history["season"] == season])
    team_games = team_games.sort_values(["team", "game_date", "game_id"])

    if team_games.empty:
        # Opening night: nobody has played this season. Every window is
        # undefined, which is what the first games of any season look like
        # anyway, and Elo still carries over from the season before.
        # Dtypes are set explicitly: an empty frame of object columns would
        # fail on the date arithmetic downstream rather than yield NaT.
        empty = pd.DataFrame(
            {
                "last_game_date": pd.Series(dtype=history["game_date"].dtype),
                "games_played": pd.Series(dtype="int64"),
                **{field: pd.Series(dtype="float64") for field in form_fields(windows)},
            }
        )
        empty.index.name = "team"
        return empty

    rows = []
    for team, played in team_games.groupby("team", sort=True):
        row: dict[str, object] = {
            "team": team,
            "last_game_date": played["game_date"].max(),
            "games_played": len(played),
        }
        for n in windows:
            if len(played) < n:
                row |= dict.fromkeys(form_fields((n,)), float("nan"))
                continue

            recent = played.tail(n)
            row[f"win_pct_{n}"] = float(recent["won"].astype(float).mean())
            row[f"pts_for_avg_{n}"] = float(recent["pts"].mean())
            row[f"pts_against_avg_{n}"] = float(recent["pts_against"].mean())
            row[f"net_rating_{n}"] = row[f"pts_for_avg_{n}"] - row[f"pts_against_avg_{n}"]  # type: ignore[operator]
            # Rates from summed makes and attempts, as during training.
            row[f"efg_pct_{n}"] = float(
                (recent["fgm"].sum() + 0.5 * recent["fg3m"].sum()) / recent["fga"].sum()
            )
        rows.append(row)

    return pd.DataFrame(rows).set_index("team")


def build_upcoming(
    scheduled: pd.DataFrame,
    history: pd.DataFrame,
    windows: tuple[int, ...] = DEFAULT_WINDOWS,
    config: EloConfig | None = None,
) -> pd.DataFrame:
    """Feature rows for scheduled games, from completed games alone.

    ``history`` must contain only games that have been played. Nothing about
    the scheduled games themselves enters their own features.
    """
    missing = set(SCHEDULE_COLUMNS) - set(scheduled.columns)
    if missing:
        raise ValueError(f"scheduled games are missing columns: {sorted(missing)}")

    config = config or EloConfig()
    ratings = current_ratings(history, config)

    seasons = scheduled["season"].unique()
    form = pd.concat([current_form(history, int(s), windows) for s in seasons])
    form = form[~form.index.duplicated(keep="last")]

    result = scheduled.copy()
    for side in ("home", "away"):
        teams = result[f"{side}_team"]
        result[f"{side}_elo_pre"] = [ratings.get(t, config.initial) for t in teams]

        joined = form.reindex(teams)
        result[f"{side}_rest_days"] = (
            result["game_date"].to_numpy() - joined["last_game_date"].to_numpy()
        ) / pd.Timedelta(days=1)
        result[f"{side}_is_back_to_back"] = result[f"{side}_rest_days"] == 1
        result[f"{side}_games_played"] = joined["games_played"].to_numpy()

        for n in windows:
            for stat in ("win_pct", "pts_for_avg", "pts_against_avg", "net_rating", "efg_pct"):
                result[f"{side}_{stat}_{n}"] = joined[f"{stat}_{n}"].to_numpy()

    result["elo_diff"] = result["home_elo_pre"] - result["away_elo_pre"]
    result["elo_expected_home_win"] = [
        expected_home_win(h, a, config)
        for h, a in zip(result["home_elo_pre"], result["away_elo_pre"], strict=True)
    ]
    result["rest_diff"] = result["home_rest_days"] - result["away_rest_days"]
    for n in windows:
        result[f"net_rating_diff_{n}"] = (
            result[f"home_net_rating_{n}"] - result[f"away_net_rating_{n}"]
        )

    return result

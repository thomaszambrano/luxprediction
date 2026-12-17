import pandas as pd


def validate_games(df: pd.DataFrame) -> list[str]:
    problems: list[str] = []

    counts = df.groupby("GAME_ID").size()
    bad = counts[counts != 2]
    if len(bad) > 0:
        problems.append(f"{len(bad)} games do not have exactly 2 rows")

    home_counts = df.groupby("GAME_ID")["is_home"].sum()
    bad_home = home_counts[home_counts != 1]
    if len(bad_home) > 0:
        problems.append(f"{len(bad_home)} games do not have exactly one home team")

    zero_rows = ((df["PTS"] <= 0) | (df["MIN"] <= 0)).sum()
    if zero_rows > 0:
        problems.append(f"{zero_rows} rows have zero points or minutes")

    null_dates = df["GAME_DATE"].isna().sum()
    if null_dates > 0:
        problems.append(f"{null_dates} rows have a null game date")

    expected = {"2", "4", "5", "6"}
    unexpected = set(df["season_type"].unique()) - expected
    if unexpected:
        problems.append(f"unexpected season types: {sorted(unexpected)}")

    return problems

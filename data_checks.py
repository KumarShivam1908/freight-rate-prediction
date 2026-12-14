"""Checks to run on a clean file before training or predicting, and on predictions before submitting.

Each check adds one line to a report. FAIL means stop. WARN means look at it, then decide.

    stop_if_failed(check_loads(final, "2025-11-01", "2025-12-31", expected_rows=12000))
    stop_if_failed(compare_with_raw(final, raw_final))

Feature_Engineering.ipynb runs the checks on the real files and on files broken on purpose.
"""
import numpy as np
import pandas as pd

from preprocessing import BAD_LABEL_FACTOR, COORDINATES, EQUIPMENT_CODES, FLAGS

TEXT = ["load_id", "pickup", "delivery", "equipment"]
INPUTS = ["distance", "weight", "market_index", "trend", "days_to_quarter_end", "qe_ramp", "dow", *COORDINATES]
NUMERIC = [*INPUTS, "log_distance", "equipment_code", "qe_ramp_reefer", "qe_ramp_flatbed"]
PRICES = ["posted_rate", "log_rpm"]


def add_line(report, level, check, problems):
    """Add one line. `problems` is True/False per row, or one value for the whole file."""
    count = int(np.sum(problems))
    result = level if count > 0 else "ok"
    report.append({"result": result, "check": check, "problems": count})


# ---------------------------------------------------------------- checks on a file of loads

def check_loads(loads, first_day, last_day, expected_rows):
    """Check that a clean file is complete and that every value is possible."""
    has_prices = "posted_rate" in loads
    report = []

    wrong = wrong_columns(loads, has_prices)
    add_line(report, "FAIL", "columns present with the right type", len(wrong))
    if wrong:                                  # the other checks need these columns
        return pd.DataFrame(report)

    check_whole_file(report, loads, first_day, last_day, expected_rows)
    check_single_fields(report, loads)
    check_fields_agree(report, loads)
    if has_prices:
        check_prices(report, loads)
    return pd.DataFrame(report)


def wrong_columns(loads, has_prices):
    """Names of the columns that are missing or have the wrong type."""
    numeric = NUMERIC + PRICES if has_prices else NUMERIC
    wrong = []
    for column in [*TEXT, *FLAGS, "date", *numeric]:
        if column not in loads:
            wrong.append(column)
        elif column in numeric and not pd.api.types.is_numeric_dtype(loads[column]):
            wrong.append(column)
        elif column == "date" and not pd.api.types.is_datetime64_any_dtype(loads[column]):
            wrong.append(column)
    return wrong


def check_whole_file(report, loads, first_day, last_day, expected_rows):
    all_days = pd.date_range(first_day, last_day)
    loads_per_day = loads.groupby("date").size().reindex(all_days, fill_value=0)

    add_line(report, "FAIL", "expected number of rows", len(loads) != expected_rows)
    add_line(report, "FAIL", "load_id is unique", loads["load_id"].duplicated())
    add_line(report, "FAIL", "no dates outside the window", ~loads["date"].isin(all_days))
    add_line(report, "FAIL", "every day has loads", loads_per_day == 0)
    add_line(report, "WARN", "no day under half the usual number of loads", loads_per_day < loads_per_day.median() / 2)
    for flag in FLAGS:
        add_line(report, "WARN", f"{flag} in under 5% of rows", loads[flag].mean() > 0.05)


def check_single_fields(report, loads):
    must_be_filled = loads[TEXT + NUMERIC].drop(columns="weight").replace([np.inf, -np.inf], np.nan)
    weight_ok = loads["weight"].isna() | loads["weight"].between(5000, 47500)

    add_line(report, "FAIL", "no blanks (only weight may be blank)", must_be_filled.isna().any(axis=1))
    add_line(report, "FAIL", "equipment is a known type", ~loads["equipment"].isin(EQUIPMENT_CODES))
    add_line(report, "FAIL", "weight is 5,000 to 47,500 lb", ~weight_ok)
    add_line(report, "FAIL", "market_index is 0.5 to 2", ~loads["market_index"].between(0.5, 2))


def check_fields_agree(report, loads):
    miles = straight_line_miles(loads)
    distance_ok = loads["distance"].between(miles, 1.5 * miles + 70)
    index_by_day = loads.groupby("date")["market_index"]
    gap_to_day = loads["market_index"] - index_by_day.transform("median")
    overnight_move = index_by_day.mean().diff()

    add_line(report, "FAIL", "road distance fits the straight line", ~distance_ok)
    add_line(report, "WARN", "market_index within 0.15 of the day's median", gap_to_day.abs() > 0.15)
    add_line(report, "WARN", "market_index moves under 0.15 overnight", overnight_move.abs() > 0.15)


def straight_line_miles(loads):
    """Great-circle distance between pickup and delivery (haversine formula)."""
    lat1, lon1, lat2, lon2 = [np.radians(loads[column]) for column in COORDINATES]
    north_south = np.sin((lat2 - lat1) / 2) ** 2
    east_west = np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    earth_radius_miles = 3959
    return 2 * earth_radius_miles * np.arcsin(np.sqrt(north_south + east_west))


def check_prices(report, loads):
    rate_per_mile = loads["posted_rate"] / loads["distance"]
    odd = ~rate_per_mile.between(1.2, 4.5)

    add_line(report, "WARN", "price is $1.20 to $4.50 per mile", odd)
    add_line(report, "FAIL", "odd prices in under 3% of loads", odd.mean() > 0.03)


def stop_if_failed(report):
    failed = report.loc[report["result"] == "FAIL", "check"]
    if len(failed) > 0:
        raise ValueError("Data checks failed: " + "; ".join(failed))


# ---------------------------------------------------------------- comparisons with another file

def compare_with_raw(loads, raw):
    """Cleaning may only fill blanks and remove minus signs. Every index and weight in the raw file must survive."""
    report = []
    same_loads = loads["load_id"].tolist() == raw["load_id"].tolist()
    add_line(report, "FAIL", "same loads in the same order as the raw file", not same_loads)
    if not same_loads:                         # rows can't be compared one by one
        return pd.DataFrame(report)

    for column in ("market_index", "weight"):
        given = raw[column].notna()
        unchanged = np.isclose(loads[column], raw[column].abs())
        add_line(report, "FAIL", f"{column} unchanged where the raw file has one", given & ~unchanged)
    return pd.DataFrame(report)


def check_predictions(loads, predictions, prep):
    """Catch mistakes that score.py accepts. `prep` is a fitted Preprocessor."""
    same_order = predictions["load_id"].tolist() == loads["load_id"].tolist()
    priced = loads.assign(posted_rate=predictions["predicted_rate"].to_numpy())
    ratio = prep.label_ratio(priced)           # predicted price / typical price for that distance and equipment
    looks_normal = ratio.between(1 / BAD_LABEL_FACTOR, BAD_LABEL_FACTOR)

    report = []
    add_line(report, "FAIL", "same loads in the same order", not same_order)
    add_line(report, "FAIL", "no price would count as a bad label", ~looks_normal)
    add_line(report, "WARN", "median price within 10% of the typical rate", abs(ratio.median() - 1) > 0.10)
    return pd.DataFrame(report)


def compare_with_training(train, new):
    """How far each input moved, and how many new loads lie outside the training range."""
    rows = {}
    for column in INPUTS:
        old_values, new_values = train[column], new[column]
        outside = (new_values < old_values.min()) | (new_values > old_values.max())
        rows[column] = {"training mean": old_values.mean(),
                        "new mean": new_values.mean(),
                        "shift (training sd)": (new_values.mean() - old_values.mean()) / old_values.std(),
                        "% outside training range": 100 * outside.mean()}
    return pd.DataFrame(rows).T

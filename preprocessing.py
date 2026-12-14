"""Cleaning and features for the freight-rate data.

Two kinds of step, kept apart on purpose:

1. Steps that never look at a price. `clean_files` runs them once on all three files.
2. Steps that learn from the training loads (bad-label table, fill values, lane effect).
   They live in `Preprocessor`, which must be refitted on the training part of every fold.

Typical use:

    train, final, december = clean_files(raw_train, raw_final, raw_december)
    prep = Preprocessor()
    past_ready = prep.fit_transform_train(past)     # bad labels dropped, lane_effect out-of-fold
    future_ready = prep.transform(future)           # every row kept
    score_on = ~prep.is_bad_label(future)           # used for scoring only

The target is log_rpm = log(posted_rate / distance). Dollars = exp(log_rpm) * distance.
Preprocessing.ipynb explains each choice and shows the evidence.
"""
import json

import numpy as np
import pandas as pd

EQUIPMENT_CODES = {"Dry Van": 0, "Reefer": 1, "Flatbed": 2}
TREND_START = pd.Timestamp("2025-01-01")
RAMP_DAYS = 28                                # prices climb over the last four weeks of a quarter
WEIGHT_MIDPOINT, WEIGHT_WIDTH = 30000, 4500   # centre and steepness (lb) of the weight S-curve
DISTANCE_BINS = [0, 100, 150, 250, 400, 700, 1200, 2000, np.inf]
BAD_LABEL_FACTOR = 1.6                        # bad if more than 1.6x above or below the typical rate
MIDDLE_LOG_DISTANCE = 6.8                     # about 900 miles; distance curves are centred here
LANE_SHRINKAGE = 2                            # acts like two extra loads with no lane effect
LANE_FOLDS = 5

KEYS = ["load_id", "date", "pickup", "delivery", "equipment"]
FLAGS = ["was_negative_weight", "was_missing_weight", "was_missing_index"]   # for auditing, never features
COORDINATES = ["pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]
CORE_FEATURES = ["distance", "log_distance", "equipment_code", "weight", "weight_curve", "market_index", "trend",
                 "days_to_quarter_end", "qe_ramp", "qe_ramp_reefer", "qe_ramp_flatbed", *COORDINATES, "lane_effect"]
OPTIONAL_FEATURES = ["dow"]
TARGET = "log_rpm"

# The final lists, chosen in Feature_Engineering.ipynb. A hybrid model uses TIME_FEATURES in its linear part
# and TREE_FEATURES in its trees.
TIME_FEATURES = ["market_index", "trend", "qe_ramp", "qe_ramp_reefer", "qe_ramp_flatbed"]
LINEAR_FEATURES = ["log_distance", "equipment_code", "weight_curve", "lane_effect", *COORDINATES, *TIME_FEATURES]
TREE_FEATURES = ["distance", "equipment_code", "weight", "lane_effect", *COORDINATES]
PLACE_REACH_DEGREES = 8                       # how far one city informs another in place_columns

FITTED = ["weight_curve", "lane_effect"]      # these two only exist after Preprocessor has run
CLEAN_COLUMNS = KEYS + FLAGS + [c for c in CORE_FEATURES if c not in FITTED] + OPTIONAL_FEATURES


# ---------------------------------------------------------------- steps that never look at a price

def build_city_table(*frames):
    """One row per city with its supplied latitude and longitude."""
    places = []
    for frame in frames:
        for end in ("pickup", "delivery"):
            place = frame[[end, f"{end}_lat", f"{end}_lon"]]
            places.append(place.set_axis(["city", "lat", "lon"], axis=1))
    cities = pd.concat(places).drop_duplicates().set_index("city").sort_index()
    if not cities.index.is_unique:
        raise ValueError("A city appears with more than one pair of coordinates")
    return cities


def daily_index(frame):
    """Average of the market_index values that are present, for each date."""
    return frame.groupby("date")["market_index"].mean()


def clean(frame, index_by_day, cities):
    """Fix signs, fill the index, add date and shape features. Uses no prices and learns nothing.

    Blank weights stay blank here: their fill value is learned from training loads in Preprocessor.
    `quote_signal` is dropped by not being in CLEAN_COLUMNS.
    """
    out = frame.copy()
    for column in ("pickup", "delivery", "equipment"):
        out[column] = out[column].str.strip()
    unknown = set(out["equipment"]) - set(EQUIPMENT_CODES)
    if unknown:
        raise ValueError(f"Unknown equipment: {unknown}")

    out["was_negative_weight"] = out["weight"] < 0
    out["was_missing_weight"] = out["weight"].isna()
    out["weight"] = out["weight"].astype(float).abs()

    if "market_index" not in out:                     # the December file has no index
        out["market_index"] = np.nan
    out["was_missing_index"] = out["market_index"].isna()
    out["market_index"] = out["market_index"].fillna(out["date"].map(index_by_day))

    for end in ("pickup", "delivery"):                # the December file has no coordinates
        for axis in ("lat", "lon"):
            if f"{end}_{axis}" not in out:
                out[f"{end}_{axis}"] = out[end].map(cities[axis])

    out["distance"] = out["distance"].astype(float)
    out["log_distance"] = np.log(out["distance"])
    out["equipment_code"] = out["equipment"].map(EQUIPMENT_CODES)

    out["trend"] = (out["date"] - TREND_START).dt.days / 365
    out["dow"] = out["date"].dt.dayofweek.astype("int64")
    out["days_to_quarter_end"] = (out["date"] + pd.offsets.QuarterEnd(0) - out["date"]).dt.days
    out["qe_ramp"] = (RAMP_DAYS - out["days_to_quarter_end"].clip(upper=RAMP_DAYS)) / RAMP_DAYS
    out["qe_ramp_reefer"] = out["qe_ramp"] * (out["equipment"] == "Reefer")
    out["qe_ramp_flatbed"] = out["qe_ramp"] * (out["equipment"] == "Flatbed")

    if "posted_rate" not in out:
        return out[CLEAN_COLUMNS]
    out[TARGET] = np.log(out["posted_rate"] / out["distance"])
    return out[CLEAN_COLUMNS + ["posted_rate", TARGET]]


def clean_files(train, final, december):
    """Clean the three raw files. Every row is kept and the columns line up."""
    cities = build_city_table(train, final)
    december = december.assign(load_id="DEC-" + december["date"].dt.strftime("%d"))   # the file has no id
    return (clean(train, daily_index(train), cities),
            clean(final, daily_index(final), cities),
            clean(december, daily_index(final), cities))


def weight_curve(pounds):
    """S-curve from 0 (light) to 1 (heavy): flat at both ends, steepest at 30,000 lb."""
    return 1 / (1 + np.exp(-(pounds - WEIGHT_MIDPOINT) / WEIGHT_WIDTH))


# ---------------------------------------------------------------- small linear algebra helpers

def one_hot(values, categories):
    """0/1 column per category. A value outside `categories` gets all zeros."""
    codes = pd.Index(categories).get_indexer(values)
    return (codes[:, None] == np.arange(len(categories))).astype(float)


def ridge(x, y, penalty=1e-2):
    """Least squares with a tiny penalty, so overlapping one-hot columns stay solvable."""
    return np.linalg.solve(x.T @ x + penalty * np.eye(x.shape[1]), x.T @ y)


# ---------------------------------------------------------------- steps learned from training loads

def lane_key(frame):
    """A lane is a directed pickup|delivery pair: A to B is not the same lane as B to A."""
    return frame["pickup"] + "|" + frame["delivery"]


def baseline_residuals(frame):
    """What is left of log_rpm after distance, weight, equipment, index, both cities and the exact day."""
    d = frame["log_distance"].to_numpy() - MIDDLE_LOG_DISTANCE
    x = np.column_stack([
        np.ones(len(frame)), d, d**2, d**3, d**4, frame["weight_curve"],
        frame["equipment_code"] == 1, frame["equipment_code"] == 2,
        frame["market_index"], frame["qe_ramp_reefer"], frame["qe_ramp_flatbed"],
        *(one_hot(frame[c], sorted(frame[c].unique())) for c in ("pickup", "delivery", "date")),
    ]).astype(float)
    y = frame[TARGET].to_numpy()
    return pd.Series(y - x @ ridge(x, y), index=frame.index)


def shrunken_mean(residuals, lanes):
    """Average residual per lane, pulled towards 0 when the lane has few loads."""
    groups = residuals.groupby(lanes)
    return groups.sum() / (groups.size() + LANE_SHRINKAGE)


def out_of_fold_lane_effect(residuals, lanes):
    """Lane effect for training loads, computed for each load from the other four fifths of the data.

    This way a load's own price is never in its own average.
    """
    part = np.random.default_rng(0).integers(0, LANE_FOLDS, len(lanes))
    effect = np.zeros(len(lanes))
    for k in range(LANE_FOLDS):
        table = shrunken_mean(residuals[part != k], lanes[part != k])
        effect[part == k] = lanes[part == k].map(table).fillna(0)
    return effect


def distance_bin(frame):
    return pd.cut(frame["distance"], DISTANCE_BINS, labels=False)


class Preprocessor:
    """Everything that is learned from training loads. Fit it on the training part of a fold only.

    Input frames come from `clean_files`. Learned state:
        rate_table     median $/mile for each distance bin (rows) and equipment code (columns)
        weight_median  fill value for blank weights
        lanes          shrunken average baseline residual for each lane
    """

    def fit(self, train):
        self.fit_transform_train(train)
        return self

    def fit_transform_train(self, train):
        """Learn everything, and return the training loads ready for a model, without the bad labels."""
        rate = train["posted_rate"] / train["distance"]
        self.rate_table = rate.groupby([distance_bin(train), train["equipment_code"]]).median().unstack()
        if self.rate_table.shape != (len(DISTANCE_BINS) - 1, 3) or self.rate_table.isna().any(axis=None):
            raise ValueError("Some distance/equipment group has no training loads")

        kept = train[~self.is_bad_label(train)]
        self.weight_median = float(kept["weight"].median())
        kept = self.fill_weight(kept)

        residuals, lanes = baseline_residuals(kept), lane_key(kept)
        self.lanes = shrunken_mean(residuals, lanes)
        return kept.assign(lane_effect=out_of_fold_lane_effect(residuals, lanes))

    def transform(self, frame):
        """Prepare loads that were NOT used to fit. Keeps every row and never reads a price.

        For the training loads use fit_transform_train: calling transform on them would leak their prices.
        """
        return self.fill_weight(frame).assign(lane_effect=lane_key(frame).map(self.lanes).fillna(0.0))

    def fill_weight(self, frame):
        weight = frame["weight"].fillna(self.weight_median)
        return frame.assign(weight=weight, weight_curve=weight_curve(weight))

    def label_ratio(self, frame):
        """Actual $/mile divided by the typical $/mile for that distance and equipment."""
        # One typical rate per load: its distance bin picks the row, its equipment code the column.
        typical = self.rate_table.to_numpy()[distance_bin(frame), frame["equipment_code"]]
        return frame["posted_rate"] / frame["distance"] / typical

    def is_bad_label(self, frame):
        """True where the price is corrupted. On held-out loads use it to split the score, not to drop rows."""
        ratio = self.label_ratio(frame)
        return (ratio > BAD_LABEL_FACTOR) | (ratio < 1 / BAD_LABEL_FACTOR)

    def save(self, path, cities):
        """Write the learned state as JSON, with the city table so new loads can be given coordinates."""
        state = {
            "weight_median": self.weight_median,
            "rate_table": self.rate_table.to_numpy().tolist(),
            "lanes": self.lanes.to_dict(),
            "cities": {city: [row.lat, row.lon] for city, row in cities.iterrows()},
        }
        with open(path, "w", encoding="utf-8") as file:
            json.dump(state, file, indent=1)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as file:
            state = json.load(file)
        prep = cls()
        prep.weight_median = state["weight_median"]
        prep.rate_table = pd.DataFrame(state["rate_table"])
        prep.lanes = pd.Series(state["lanes"], dtype=float)
        prep.cities = pd.DataFrame.from_dict(state["cities"], orient="index", columns=["lat", "lon"])
        return prep


# ---------------------------------------------------------------- splits that copy the real task

# The number is the last training month. The test is always the next two months.
DEVELOPMENT_FOLDS = {"test Apr-May": 3, "test May-Jun": 4, "test Jun-Jul": 5, "test Jul-Aug": 6}
CONFIRMATION_MONTH = 8
# City groups to hide in each fold, one at a time, for the new-city test.
HIDDEN_GROUPS = {"test Apr-May": [0, 1], "test May-Jun": [2, 3], "test Jun-Jul": [4, 5], "test Jul-Aug": [6, 7]}


def forward_split(train, last_month):
    """Learn from January to `last_month`, test on the next two months."""
    month = train["date"].dt.month
    past = train[month <= last_month]
    future = train[month.isin([last_month + 1, last_month + 2])]
    return past, future


def new_city_split(train, city_groups, last_month, group):
    """The same months, but one group of cities is hidden from the past and is the only thing tested.

    `city_groups` is data/processed/city_groups.csv: one row per training load, in the same order.
    """
    if not city_groups["load_id"].equals(train["load_id"]):
        raise ValueError("city_groups and train must hold the same loads in the same order")
    touches_group = (city_groups["pickup_group"] == group) | (city_groups["delivery_group"] == group)
    past, _ = forward_split(train[~touches_group], last_month)
    _, future = forward_split(train[touches_group], last_month)
    return past, future


# ---------------------------------------------------------------- places for a linear model

def training_cities(train):
    """Coordinates of the cities seen in training, one row per city."""
    cities = train.groupby("pickup")[["pickup_lat", "pickup_lon"]].first()
    return cities.set_axis(["lat", "lon"], axis=1)


def place_columns(frame, end, cities):
    """One column per training city: 1 if the load's pickup (or delivery) is there, fading to 0 far away.

    `end` is "pickup" or "delivery". A city never seen in training gets its values from the cities around it.
    Trees do not need this: they use the four raw coordinates.
    """
    lat_gap = np.subtract.outer(frame[f"{end}_lat"].to_numpy(), cities["lat"].to_numpy())
    lon_gap = np.subtract.outer(frame[f"{end}_lon"].to_numpy(), cities["lon"].to_numpy())
    squared_distance = lat_gap ** 2 + lon_gap ** 2
    return np.exp(-squared_distance / (2 * PLACE_REACH_DEGREES ** 2))

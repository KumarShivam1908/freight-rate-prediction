"""The final model: one equation for the price, with every part estimated together.

    log_rpm =  distance curve + weight curve + equipment                      (the trip)
             + market index x (a + b * log distance) + market shift
             + trend + quarter-end ramp for each equipment type               (the market)
             + pickup city + delivery city                                    (smooth over the map)
             + lane + noise

The first two groups are ordinary regression coefficients. Cities and lanes are random effects: each is pulled
towards its neighbours (cities) or towards zero (lanes), by an amount the data decides. This is a linear mixed model,
which is the same thing as a Gaussian process with a sum of simple kernels.

How strongly to pull (`settings`) is learned by maximum likelihood on the training loads alone, so it needs no
validation set. Model_Training.ipynb explains each part and compares the model with others.
"""
import numpy as np
import pandas as pd
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from preprocessing import MIDDLE_LOG_DISTANCE, lane_key

BREAK = 0.05                                  # an overnight index move this unusual is a break in the market
RAMP_DAYS = 42                                # the squared ramp starts six weeks before quarter end
SETTINGS = ["noise", "city", "city_reach", "lane"]
START = [1.5, 3.0, 10.0, 1.0]                 # spreads in percent of price; reach in degrees on the map
CITY_OWN = 0.01                               # spread not shared with neighbours. The data puts it at about zero
MARKET_COLUMNS = ["index", "index x distance", "shift", "trend", "ramp", "ramp x reefer", "ramp x flatbed"]
WEAK_PRIOR = 1e-4                             # lets a coefficient stay at 0 when the training loads say nothing about it


def market_shift(*frames):
    """Sum of all breaks in the index so far, in steps of 0.1. Uses no prices.

    The index follows a weekly cycle, so each overnight move is compared with the usual one for that weekday.
    """
    daily = pd.concat(frames).groupby("date")["market_index"].mean()
    overnight = daily.diff()
    unusual = overnight - overnight.groupby(daily.index.dayofweek).transform("median")
    return unusual.where(unusual.abs() > BREAK, 0).cumsum() * 10


def trip_and_market(loads, shift):
    """The regression columns."""
    distance = loads["log_distance"] - MIDDLE_LOG_DISTANCE
    reefer, flatbed = loads["equipment_code"] == 1, loads["equipment_code"] == 2
    index = loads["market_index"] - 1
    ramp = (1 - loads["days_to_quarter_end"].clip(upper=RAMP_DAYS) / RAMP_DAYS) ** 2
    return pd.DataFrame({
        "constant": 1.0,
        "distance": distance, "distance^2": distance**2, "distance^3": distance**3, "distance^4": distance**4,
        "weight_curve": loads["weight_curve"], "reefer": reefer, "flatbed": flatbed,
        "index": index, "index x distance": index * distance, "shift": loads["date"].map(shift),
        "trend": loads["trend"], "ramp": ramp, "ramp x reefer": ramp * reefer, "ramp x flatbed": ramp * flatbed,
    }).astype(float)


def indicator(values, categories):
    """Sparse 0/1 table with one column per category. A value outside `categories` gets a row of zeros."""
    codes = pd.Index(categories).get_indexer(values)
    known = np.flatnonzero(codes >= 0)
    return sparse.csr_matrix((np.ones(len(known)), (known, codes[known])), shape=(len(codes), len(categories)))


class FreightModel:
    """`cities` is the table of all cities, also those without prices. `shift` comes from market_shift.

    `columns` makes the regression columns. Pass another function to test an idea.
    """

    def __init__(self, cities, shift, columns=trip_and_market):
        self.cities, self.shift, self.columns = cities, shift, columns

    def design(self, loads):
        """Two tables: the main effects (regression and cities), and one column per lane."""
        main = [sparse.csr_matrix(self.columns(loads, self.shift).to_numpy()),
                indicator(loads["pickup"], self.cities.index), indicator(loads["delivery"], self.cities.index)]
        return sparse.hstack(main).tocsr(), indicator(lane_key(loads), self.lanes)

    def fit(self, loads, settings=None):
        """Learn the settings from `loads` (unless given), then all effects."""
        self.lanes = sorted(lane_key(loads).unique())
        self.coefficients = list(self.columns(loads.head(1), self.shift))
        price = loads["log_rpm"].to_numpy() * 100
        main, lane = self.design(loads)

        # Everything the solver needs from the loads, added up once
        self.n_loads, self.price_squared = len(price), price @ price
        self.main_main, self.main_price = (main.T @ main).toarray(), main.T @ price
        self.main_lane, self.lane_price = (main.T @ lane).toarray(), lane.T @ price
        self.lane_size = np.asarray(lane.sum(axis=0)).ravel()

        if settings is None:
            start = np.log(START)
            result = minimize(self.solve, start, method="L-BFGS-B", options={"eps": 1e-3, "maxiter": 60},
                              bounds=[(value - 3, value + 3) for value in start])
            settings = np.exp(result.x)
        self.settings = dict(zip(SETTINGS, settings))
        self.score = self.solve(np.log(settings))
        return self

    def solve(self, log_settings):
        """Best effects for these settings. Returns -2 x log likelihood: lower means the settings fit better."""
        noise, city, reach, lane = np.exp(log_settings)
        n_fixed, n_cities = len(self.coefficients), len(self.cities)

        # Cities close together get similar effects
        place = self.cities[["lat", "lon"]].to_numpy()
        gap_squared = ((place[:, None] - place[None]) ** 2).sum(axis=2)
        alike = city**2 * np.exp(-gap_squared / (2 * reach**2)) + CITY_OWN**2 * np.eye(n_cities)
        pull = np.linalg.inv(alike)

        a = self.main_main / noise**2
        pickup, delivery = slice(n_fixed, n_fixed + n_cities), slice(n_fixed + n_cities, n_fixed + 2 * n_cities)
        a[pickup, pickup] += pull
        a[delivery, delivery] += pull
        a[range(n_fixed), range(n_fixed)] += WEAK_PRIOR

        # Lanes don't overlap, so their part of the equations is diagonal and can be solved away first
        lane_weight = self.lane_size / noise**2 + lane**-2
        self.through_lanes = self.main_lane / noise**2 / lane_weight
        a -= self.through_lanes @ self.main_lane.T / noise**2
        b = (self.main_price - self.through_lanes @ self.lane_price) / noise**2
        self.factor, self.lane_weight = cho_factor(a, lower=True), lane_weight
        self.main_effect = cho_solve(self.factor, b)
        self.lane_effect = self.lane_price / noise**2 / lane_weight - self.through_lanes.T @ self.main_effect

        misfit = (self.price_squared - self.main_effect @ self.main_price - self.lane_effect @ self.lane_price) / noise**2
        size_of_prior = 2 * np.linalg.slogdet(alike)[1] + 2 * len(self.lanes) * np.log(lane)
        size_of_posterior = 2 * np.log(np.diag(self.factor[0])).sum() + np.log(lane_weight).sum()
        return misfit + 2 * self.n_loads * np.log(noise) + size_of_prior + size_of_posterior

    def predict(self, loads):
        """Predicted log_rpm."""
        main, lane = self.design(loads)
        return (main @ self.main_effect + lane @ self.lane_effect) / 100

    def market_part(self, loads):
        """The share of the prediction that comes from the market: index, shift, trend and quarter end."""
        columns = self.columns(loads, self.shift)
        effects = self.effects()
        effects[~effects.index.isin(MARKET_COLUMNS)] = 0
        return columns @ effects / 100

    def uncertainty(self, loads):
        """Standard deviation of each prediction in percent: what we don't know about the effects, plus noise."""
        main, lane = self.design(loads)
        new_lane = ~lane_key(loads).isin(self.lanes).to_numpy()
        main = main.toarray() - lane @ self.through_lanes.T
        from_effects = (main * cho_solve(self.factor, main.T).T).sum(axis=1) + lane @ (1 / self.lane_weight)
        return np.sqrt(from_effects + new_lane * self.settings["lane"] ** 2 + self.settings["noise"] ** 2)

    def effects(self):
        """The regression coefficients, in percent of price."""
        return pd.Series(self.main_effect[:len(self.coefficients)].copy(), index=self.coefficients)

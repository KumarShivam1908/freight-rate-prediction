"""Check that the GPU environment works, by training on the project data.

Run from the repository root:

    python check_gpu.py      (with the "gpu" conda environment active)

Each library trains the same model on CPU and GPU. Loads before September are
used for training and September-October for the error. LightGBM runs on the CPU
only, because its standard Windows package is built without GPU support.

Add --copies 20 to repeat the training rows and see how speed changes with size.
"""
from __future__ import annotations

import argparse
import subprocess
import threading
import time

import catboost
import lightgbm
import numpy as np
import pandas as pd
import xgboost

ROUNDS, DEPTH, RATE = 1000, 8, 0.05
FEATURES = ["distance", "equipment", "weight", "pickup_lat", "pickup_lon", "delivery_lat", "delivery_lon"]


def load() -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame, np.ndarray]:
    frame = pd.read_csv("data/train_test.csv", parse_dates=["date"])
    frame["weight"] = frame["weight"].abs()
    frame["equipment"] = frame["equipment"].map({"Dry Van": 0, "Reefer": 1, "Flatbed": 2})
    target = np.log(frame["posted_rate"] / frame["distance"])
    usable = target.between(np.log(1.2), np.log(4.5))
    past = frame["date"] < "2025-09-01"
    x = frame[FEATURES].astype("float32")
    return x[usable & past], target[usable & past].to_numpy(), x[usable & ~past], target[usable & ~past].to_numpy()


def train_xgboost(x, y, x_test, gpu: bool) -> np.ndarray:
    settings = {"device": "cuda" if gpu else "cpu", "tree_method": "hist", "max_depth": DEPTH, "eta": RATE}
    model = xgboost.train(settings, xgboost.DMatrix(x, y), ROUNDS)
    used = "cuda" if "cuda" in model.save_config() else "cpu"
    if gpu and used != "cuda":
        raise RuntimeError("XGBoost fell back to the CPU")
    return model.predict(xgboost.DMatrix(x_test))


def train_catboost(x, y, x_test, gpu: bool) -> np.ndarray:
    model = catboost.CatBoostRegressor(iterations=ROUNDS, depth=DEPTH, learning_rate=RATE, verbose=False,
                                       allow_writing_files=False, task_type="GPU" if gpu else "CPU")
    return model.fit(x, y).predict(x_test)


def train_lightgbm(x, y, x_test, gpu: bool) -> np.ndarray:
    settings = {"num_leaves": 2**DEPTH - 1, "max_depth": DEPTH,
                "learning_rate": RATE, "verbose": -1}
    return lightgbm.train(settings, lightgbm.Dataset(x, y), ROUNDS).predict(x_test)


class GpuMemory:
    """Records how much extra GPU memory is claimed while a block runs."""

    def __enter__(self):
        self._start = self._peak = self._read()
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._poll, daemon=True)
        self._thread.start()
        return self

    @staticmethod
    def _read() -> int:
        command = ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
        return int(subprocess.run(command, capture_output=True, text=True, check=True).stdout.split()[0])

    def _poll(self) -> None:
        while not self._stop.wait(0.2):
            self._peak = max(self._peak, self._read())

    def __exit__(self, *_):
        self._stop.set()
        self._thread.join()
        self.extra = self._peak - self._start


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare CPU and GPU training.")
    parser.add_argument("--copies", type=int, default=1, help="repeat the training rows this many times")
    copies = parser.parse_args().copies

    x, y, x_test, y_test = load()
    x, y = pd.concat([x] * copies, ignore_index=True), np.tile(y, copies)
    print(f"Training rows: {len(x):,}   rounds: {ROUNDS}   depth: {DEPTH}\n")
    print(f"{'library':<10}{'device':<8}{'seconds':>8}{'error %':>9}{'GPU MB used':>13}")
    for name, train in [("xgboost", train_xgboost), ("catboost", train_catboost), ("lightgbm", train_lightgbm)]:
        for gpu in (False,) if name == "lightgbm" else (False, True):
            try:
                with GpuMemory() as monitor:
                    start = time.perf_counter()
                    predicted = train(x, y, x_test, gpu)
                    seconds = time.perf_counter() - start
                error = np.mean(np.abs(np.exp(predicted - y_test) - 1)) * 100
                print(f"{name:<10}{'GPU' if gpu else 'CPU':<8}{seconds:>8.1f}{error:>9.2f}{monitor.extra:>13}")
            except Exception as problem:  # report and carry on with the next library
                print(f"{name:<10}{'GPU' if gpu else 'CPU':<8}FAILED: {str(problem).strip().splitlines()[0]}")


if __name__ == "__main__":
    main()

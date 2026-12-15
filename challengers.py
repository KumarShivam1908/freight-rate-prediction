"""Models that try to beat FreightModel: LightGBM and TabM, a neural network (Gorishniy et al., ICLR 2025).

Each can be trained on one of three targets (`remove`):
    "nothing"      the log rate per mile itself: the standard recipe
    "market"       the price without the market part of FreightModel, so the challenger only learns the trip
    "prediction"   what FreightModel gets wrong: boosting on top of it

Hyperparameters are searched with Optuna and every trial is logged to Weights & Biases. Early stopping uses a random
10% of the training loads, never the test months.

Run a search:  python challengers.py lightgbm market --trials 30

Log in once with `wandb login` to see the trials online. To run without W&B, set WANDB_MODE=disabled: all trials are
also saved in results/.
"""
import argparse
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

from freight_model import FreightModel, market_shift
from preprocessing import COORDINATES, DEVELOPMENT_FOLDS, Preprocessor, build_city_table, forward_split

FEATURES = ["distance", "equipment_code", "weight", "market_index", "lane_effect", *COORDINATES]
TIME_FEATURES = ["trend", "days_to_quarter_end", "dow", "market_shift"]     # only used with remove="nothing"
RESULTS = Path("results")
PROJECT = "freight-rates"


# ---------------------------------------------------------------- data

def read_clean(name):
    return pd.read_csv(f"data/processed/{name}_clean.csv", parse_dates=["date"], float_precision="round_trip")


def prepare(past, future, cities, shift):
    """Fit the preprocessing and FreightModel on the past. Returns both parts ready for any model."""
    prep = Preprocessor()
    past_ready = prep.fit_transform_train(past)
    future_ready = prep.transform(future)
    model = FreightModel(cities, shift).fit(past_ready)
    parts = []
    for loads in (past_ready, future_ready):
        parts.append(loads.assign(market_shift=loads["date"].map(shift), nothing=0.0,
                                  market=model.market_part(loads), prediction=model.predict(loads)))
    return parts[0], parts[1].assign(trusted=~prep.is_bad_label(future)), model


def development_folds():
    train, final = read_clean("train"), read_clean("validation")
    cities, shift = build_city_table(train, final), market_shift(train, final)
    return {name: prepare(*forward_split(train, last_month), cities, shift)
            for name, last_month in DEVELOPMENT_FOLDS.items()}


def percent_error(loads, log_rpm):
    """Error in percent of the actual price, for loads without a corrupted price. Above 0 means too high."""
    error = (np.exp(log_rpm) * loads["distance"] / loads["posted_rate"] - 1) * 100
    return error[loads["trusted"]]


def early_stopping_part(n_loads, share=0.1):
    """True for the random loads that decide when to stop."""
    return np.random.default_rng(0).random(n_loads) < share


# ---------------------------------------------------------------- LightGBM

def lightgbm_space(trial):
    return {"learning_rate": trial.suggest_float("learning_rate", 0.01, 0.1, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 4, 128, log=True),
            "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 20, 500, log=True),
            "feature_fraction": trial.suggest_float("feature_fraction", 0.4, 1.0),
            "bagging_fraction": trial.suggest_float("bagging_fraction", 0.5, 1.0),
            "lambda_l2": trial.suggest_float("lambda_l2", 0.01, 100, log=True)}


def lightgbm(past, future, params, remove):
    """Train on the past, return predicted log_rpm for the future and the number of trees used."""
    features = FEATURES + (TIME_FEATURES if remove == "nothing" else [])
    stop = early_stopping_part(len(past))
    target = (past["log_rpm"] - past[remove]) * 100
    model = lgb.train({**params, "bagging_freq": 1, "seed": 0, "verbose": -1},
                      lgb.Dataset(past.loc[~stop, features], target[~stop]), num_boost_round=3000,
                      valid_sets=[lgb.Dataset(past.loc[stop, features], target[stop])],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    return future[remove] + model.predict(future[features]) / 100, model.best_iteration


# ---------------------------------------------------------------- TabM

def tabm_space(trial):
    return {"learning_rate": trial.suggest_float("learning_rate", 5e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float("weight_decay", 1e-5, 1e-1, log=True),
            "n_blocks": trial.suggest_int("n_blocks", 1, 3),
            "d_block": trial.suggest_categorical("d_block", [64, 128, 256, 512]),
            "dropout": trial.suggest_float("dropout", 0.0, 0.3),
            "n_bins": trial.suggest_int("n_bins", 8, 64, log=True),
            "k": 32}


def tabm(past, future, params, remove, batch_size=1024, max_epochs=200, patience=16):
    """Train on the past, return predicted log_rpm for the future and the best epoch."""
    import torch                                        # imported here so LightGBM runs without PyTorch
    from rtdl_num_embeddings import PiecewiseLinearEmbeddings, compute_bins
    from tabm import TabM

    torch.manual_seed(0)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    numbers = [f for f in FEATURES + (TIME_FEATURES if remove == "nothing" else []) if f != "equipment_code"]
    centre, spread = past[numbers].mean(), past[numbers].std() + 1e-9
    target = ((past["log_rpm"] - past[remove]) * 100).to_numpy()
    target_mean, target_spread = target.mean(), target.std()

    def tensors(loads):
        x = torch.tensor(((loads[numbers] - centre) / spread).to_numpy(), dtype=torch.float32, device=device)
        return x, torch.tensor(loads[["equipment_code"]].to_numpy(), dtype=torch.long, device=device)

    x, equipment = tensors(past)
    y = torch.tensor((target - target_mean) / target_spread, dtype=torch.float32, device=device)
    stop = torch.tensor(early_stopping_part(len(past)), device=device)
    learn = torch.nonzero(~stop).ravel()

    embeddings = PiecewiseLinearEmbeddings(compute_bins(x[learn], n_bins=params["n_bins"]), d_embedding=16,
                                           activation=False, version="B")
    model = TabM.make(n_num_features=len(numbers), cat_cardinalities=[3], d_out=1, num_embeddings=embeddings,
                      n_blocks=params["n_blocks"], d_block=params["d_block"], dropout=params["dropout"],
                      k=params["k"]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])

    def predict(x, equipment):
        """The network holds k small models. The prediction is their average."""
        model.eval()
        with torch.no_grad():
            return torch.cat([model(a, b).squeeze(-1).mean(1) for a, b in zip(x.split(8192), equipment.split(8192))])

    best_error, best_epoch, best_weights = np.inf, 0, None
    for epoch in range(max_epochs):
        model.train()
        for batch in learn[torch.randperm(len(learn), device=device)].split(batch_size):
            loss = ((model(x[batch], equipment[batch]).squeeze(-1) - y[batch, None]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
        error = ((predict(x[stop], equipment[stop]) - y[stop]) ** 2).mean().item()
        if error < best_error:
            best_error, best_epoch = error, epoch
            best_weights = {name: value.clone() for name, value in model.state_dict().items()}
        elif epoch - best_epoch >= patience:
            break

    model.load_state_dict(best_weights)
    output = predict(*tensors(future)).cpu().numpy() * target_spread + target_mean
    return future[remove] + output / 100, best_epoch


# ---------------------------------------------------------------- search

MODELS = {"lightgbm": (lightgbm, lightgbm_space), "tabm": (tabm, tabm_space)}


def search(model_name, remove, folds, trials, fixed=None, **settings):
    """Find the hyperparameters with the lowest average error over `folds`. Saves every trial and the best one."""
    import optuna                                       # only needed for a search: see requirements-search.txt
    import wandb

    train_model, space = MODELS[model_name]
    name = f"{model_name}_{remove}"

    def one_trial(trial):
        params = {**space(trial), **(fixed or {})}
        with wandb.init(project=PROJECT, group=name, name=f"{name}-{trial.number}", config=params,
                        settings=wandb.Settings(silent=True)) as run:
            errors = []
            for step, (fold, (past, future, _)) in enumerate(folds.items()):
                predicted, rounds = train_model(past, future, params, remove, **settings)
                errors.append(percent_error(future, predicted).abs().mean())
                trial.set_user_attr(fold, errors[-1])
                run.log({f"error/{fold}": errors[-1], f"rounds/{fold}": rounds, "error/mean": np.mean(errors)})
                trial.report(np.mean(errors), step)
                if trial.should_prune():                # clearly worse than earlier trials: stop here
                    raise optuna.TrialPruned()
        return np.mean(errors)

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0),
                                pruner=optuna.pruners.MedianPruner(n_startup_trials=8))
    study.optimize(one_trial, n_trials=trials)

    RESULTS.mkdir(exist_ok=True)
    study.trials_dataframe().to_csv(RESULTS / f"{name}_trials.csv", index=False)
    best = {**study.best_params, **({"k": 32} if model_name == "tabm" else {}), **(fixed or {})}
    (RESULTS / f"{name}_best.json").write_text(json.dumps(best, indent=1))
    print(f"{name}: best error {study.best_value:.3f}% after {trials} trials")
    return best


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("model", choices=MODELS)
    parser.add_argument("remove", choices=["nothing", "market", "prediction"])
    parser.add_argument("--trials", type=int, default=30)
    parser.add_argument("--k", type=int, help="TabM only: number of models inside the network")
    arguments = parser.parse_args()
    search(arguments.model, arguments.remove, development_folds(), arguments.trials,
           fixed={"k": arguments.k} if arguments.k else None)

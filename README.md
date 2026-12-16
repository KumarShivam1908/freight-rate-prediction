# Freight rate prediction

Predict the posted price of truckloads in November–December 2025, learning from 48,000 loads in January–October 2025.

**Result:** 1.25% average error on forward-in-time tests, 1.45% for cities with no price history. The lowest possible error is about 1.14%. The predictions are in `submission/`.

## Where to start

Read `submission/Freight_Rate_Report.pdf` first. It covers the whole project in eight pages.

For more detail, each phase has a notebook with the code and evidence, and a PDF report that explains it in plain words.

| Phase | Notebook | Report | Main result |
|---|---|---|---|
| 1. Understand the data | `notebooks/EDA.ipynb` | `reports/EDA_report.pdf` | Distance and equipment set most of the price. `quote_signal` is a trap |
| 2. Clean the data, build features | `notebooks/Preprocessing.ipynb` | `reports/Preprocessing_report.pdf` | Average error of a simple model falls from 2.28% to 1.45% |
| 3. Check the data, set up tests, select features | `notebooks/Feature_Engineering.ipynb` | `reports/Feature_Engineering_report.pdf` | 13 features per model. No new idea survived testing |
| 4. Train the model, predict | `notebooks/Model_Training.ipynb` | `reports/Model_Training_report.pdf` | The market index breaks three times. One equation that knows this beats tuned LightGBM and TabM |

## Run it

```
pip install -r requirements.txt
```

Then run the four notebooks in the order above. Together they take about six minutes. Each one reads what the earlier ones wrote.

`Model_Training.ipynb` writes the predictions and calls Spotter's script. To call it yourself:

```
python score.py --predictions submission/validation_predictions.csv --december-predictions submission/december_predictions.csv --output-dir submission
```

## Repeat the hyperparameter searches (optional)

The final model tunes itself. Only the challengers, LightGBM and TabM, need a search. `Model_Training.ipynb` reads the saved results in `results/`, so you can skip this.

- **On Google Colab:** open `notebooks/Colab_Search.ipynb` there and follow its steps. It asks you to upload `colab_bundle.zip`, which is a copy of the code and the clean data. Make the zip again if you change either.
- **On your own machine:**

```
pip install -r requirements-search.txt
wandb login
python challengers.py lightgbm market --trials 40
```

To run without a Weights & Biases account, set the environment variable `WANDB_MODE=disabled`. Every trial is also saved in `results/`.

## Files

| Path | What it is |
|---|---|
| `preprocessing.py` | Cleaning, features and test splits. Every notebook after the EDA uses it |
| `data_checks.py` | Checks for the clean files and for predictions before they are submitted |
| `freight_model.py` | The final model |
| `challengers.py` | LightGBM, TabM and their hyperparameter search |
| `score.py` | Spotter's script, unchanged. It checks the format of a submission and draws the December chart |
| `submission/` | The overall report, the predictions, and the December chart made by `score.py` |
| `results/` | Every trial of the searches |
| `data/` | The raw files. `data/processed/` is created by `Preprocessing.ipynb` |
| `figures/` | Charts saved by the notebooks |
| `materials/` | The assignment as received |
| `requirements-gpu.txt`, `check_gpu.py` | Optional GPU setup. Not needed for the notebooks |

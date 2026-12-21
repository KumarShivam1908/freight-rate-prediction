# Freight rate prediction

Predict the posted price of 12,000 truckloads in November and December 2025, learning from 48,000 loads between January and October 2025.

| Average error on four forward tests | Error for cities with no price history | Lowest error possible on this data | Loads priced |
|:---:|:---:|:---:|:---:|
| **1.25%** | **1.45%** | **about 1.14%** | **12,000**, checked by `score.py` |

Errors are average percentage differences from the real price. They leave out loads with a wrongly recorded price, which no model can predict.

**Submission:** [the report](submission/Freight_Rate_Report.pdf) · [validation_predictions.csv](submission/validation_predictions.csv) · [the December chart](submission/candidate_december.png)

**In one paragraph:** the market index, a supplied number for the strength of the freight market, jumps on three days, and after each jump prices move further than the index shows. One equation that knows about these jumps beats tuned LightGBM and TabM. The main risk is the overall price level: if it is wrong, every price is off in the same direction.

## 1. What the data shows

**Distance and truck type set most of the price.** Short trips cost more per mile, probably because fixed costs such as loading are spread over fewer miles. Refrigerated trucks (reefers) cost about 13% more than dry vans, and flatbeds about 8% more, at every distance. So the model predicts the logarithm of the price per mile, which turns "13% more" into a simple addition.

![Price per mile by distance and truck type](charts/distance.svg)

**`quote_signal` is a trap, so I dropped it.** It copies the price per mile in five months, moves opposite to it in four, and has no link to it in August. In a random split it cuts the error from 2.9% to 1.7%, but in a test on August it raises it from 2.0% to 6.3%.

## 2. Data problems and how I fixed them

Every final load needs a prediction, so faulty inputs are repaired without using prices. Wrong prices are removed from training, because a wrong answer teaches the wrong lesson.

| Problem | Training loads | Final loads | What I did | Proof |
|---|---:|---:|---|---|
| Wrong price | 677 | unknown | Removed from training | Keeping them raises the error from 1.45% to 1.92% |
| Negative weight | 292 | 145 | Removed the minus sign | 1.42% error on repaired loads, 1.45% on normal ones |
| Missing weight | 300 | 165 | Used the median weight | 2.35% error, because the true weight stays unknown |
| Missing market index | 374 | 249 | Used that day's average | 1.48% error, against 2.89% with one value for all dates |

To find wrong prices, I divided each price per mile by the typical one for that distance and truck type. Normal loads score 0.80 to 1.24, and wrong ones score below 0.49 or above 2.18, with nothing in between.

![Wrong prices sit far away from normal ones](charts/badprices.svg)

## 3. How I split and tested the data

Each test copies the real task: **learn from the past, then predict the next two months.** A random split would put loads from the same day on both sides, so it would hide the real difficulties: later dates and new cities.

![Every test learns from the past and predicts the next two months](charts/splits.svg)

- **Four practice tests** compare models. They learn from January to the end of March, April, May or June.
- **Hidden cities:** eight cities in the final loads have no price history. So the 64 known cities form eight groups, and each group is hidden once to test how new cities are priced.
- **Last check:** learn from January to August, predict September and October, once at the end.

Three rules keep the future out of training. Each test learns everything again from its own months, including the cleaning rules. No price from a test month reaches a feature: I replaced every test price with a random number, and no feature changed. A more complex model must win by at least 0.05 points, in three of the four tests.

## 4. The key finding: the market index jumps three times

My first simple model priced July and August 1.3% too high. The whole market had moved. A weekly wave hides the jumps, so I compared each overnight move with the usual move for that weekday. Three jumps stand out, each more than ten times larger than any other move.

![With the weekly wave removed, three jumps stand out](charts/jumps.svg)

After a jump, prices move further than the index explains, and stay there. A model trained on January to April, which had seen only the first jump, predicted the direction and rough size of the other two. So the model gets one new input, the **market shift**: the sum of the jumps so far. November and December come after the October jump, and a model that misses it prices them 0.7% lower on average.

## 5. The model

The logarithm of the price per mile is a sum of simple parts, all estimated together: a linear mixed model.

| Part | What goes in | What the model does or finds |
|---|---|---|
| Trip | Distance, weight, truck type | Smooth curves for distance and weight |
| Market | Index (stronger on long trips), market shift, trend, last 42 days of each quarter | Prices rise about 7% a year, and end a quarter 3% to 9% higher |
| Cities | Map coordinates | A new city borrows from its neighbours |
| Routes | Pickup and delivery pair | Routes differ by about 1%. Few loads: stay near the average |

**Why this model:** it can carry a trend into new months, which decision trees cannot, and it can price a city it has never seen. It learns from the training loads alone how far to trust each city and route. Each number in it can be explained.

## 6. Results

| Average error | Apr–May | May–Jun | Jun–Jul | Jul–Aug | Mean |
|---|---:|---:|---:|---:|---:|
| Earlier simple formula | 1.31% | 1.29% | 1.32% | 1.74% | 1.41% |
| Final model without market shift | 1.36% | 1.27% | 1.28% | 1.65% | 1.39% |
| **Final model** | 1.36% | 1.22% | 1.22% | 1.19% | **1.25%** |

**Bigger models did not help.** LightGBM with the standard recipe reaches only 1.78%, partly because trees can't continue a trend. With my market part removed first, LightGBM reaches 1.30% and TabM 1.27%, and both lose to my model in all four tests. On top of my model, LightGBM gains 0.001 points, which isn't worth a second model.

![No other model gives a real improvement on mine](charts/models.svg)

## 7. The last check, and the rule I broke

I planned to run the September–October test once and change nothing. The first version missed the October jump, because I had searched only January to August with a simpler method. I fixed the search and ran the test again: the error fell from 1.38% to 1.19%.

![The first version missed the October jump. The final model follows it](charts/lastcheck.svg)

**So 1.19% isn't a clean result.** It is probably optimistic, because I changed the model after seeing these months. The real test is November and December.

## 8. The December prediction

This is the chart from `score.py` for the fixed December load, a dry van from Lexington to Fort Wayne. The price runs from $842 to $886. The weekly wave comes from the market index, and the climb towards 31 December is mostly the quarter-end effect.

![December 2025 predicted load rate](submission/candidate_december.png)

**Risks:** the overall price level (I assume the trend continues and the October jump lasts), December has no history (I assume a normal quarter end), and Laredo, a new city south of every known one, is the least certain.

## Run it

```
pip install -r requirements.txt
```

Then run the notebooks in `notebooks/` in this order. Together they take about six minutes, and each one reads what the one before wrote.

| Order | Notebook | Report | What it does |
|---|---|---|---|
| 1 | `EDA.ipynb` | [EDA report](reports/EDA_report.pdf) | Explores the data |
| 2 | `Preprocessing.ipynb` | [Preprocessing report](reports/Preprocessing_report.pdf) | Cleans the data and writes `data/processed/` |
| 3 | `Feature_Engineering.ipynb` | [Feature report](reports/Feature_Engineering_report.pdf) | Sets up the tests and selects features |
| 4 | `Model_Training.ipynb` | [Model report](reports/Model_Training_report.pdf) | Trains the model and writes `submission/` |

To check the predictions with Spotter's scorer:

```
python score.py --predictions submission/validation_predictions.csv --december-predictions submission/december_predictions.csv --output-dir submission
```

The LightGBM and TabM searches are optional, because `Model_Training.ipynb` reads their saved results in `results/`. To repeat one: `pip install -r requirements-search.txt`, then `python challengers.py lightgbm market --trials 40`. Set `WANDB_MODE=disabled` to run without a Weights & Biases account.

## Files

| Path | What it is |
|---|---|
| `preprocessing.py` | Cleaning, features and test splits |
| `freight_model.py` | The final model and the jump search |
| `challengers.py` | LightGBM, TabM and their hyperparameter search |
| `data_checks.py` | Checks for clean files and predictions, because `score.py` would accept prices in cents |
| `score.py` | Spotter's scorer, unchanged |
| `notebooks/`, `reports/` | One notebook and one short report per phase |
| `submission/` | The report, the predictions and the December chart |
| `results/` | Every trial of the searches |
| `data/` | The raw data |
| `charts/` | The charts in this README |

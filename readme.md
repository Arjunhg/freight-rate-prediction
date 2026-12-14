# Freight rate prediction

[Report](output/pdf/freight-rates.pdf) | [12,000 predictions](validation_predictions.csv) | [December inputs with predictions](data/december_chart_inputs.csv) | [Validation metrics](metrics.csv)

The model estimates USD per mile, then multiplies by shipment distance. It was developed on 48,000 loads from January through October 2025 for a November-December forecast.

## Reproduce the results

Use Python 3.11 from the repository root. The original assessment datasets are excluded from Git. Place the supplied files `train-test.csv`, `validation.csv`, `validation-predictions-template.csv` and `december-chart-inputs.csv` in the root. The original underscore names under `data/` also work. The completed December file already in this repository can serve as input since its prediction column is overwritten.

```sh
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
# On macOS or Linux use: source .venv/bin/activate
python -m pip install -r requirements.txt
python predict.py
python score.py --predictions validation_predictions.csv --december-predictions data/december_chart_inputs.csv
python -m unittest -v
python report.py
```

The unchanged scorer validates the CSVs and produces the chart below. The tests also work with just the committed outputs and dependencies. The report narrative describes this specific dataset. Spotter computes the final score using hidden labels.

## Evaluation

Each test uses only earlier loads for fitting and preprocessing. The baseline multiplies mileage by the training median price per mile for each equipment type. MAE measures the average absolute dollar error per load.

| Training period | Test period | Test loads | Baseline MAE | Model MAE | MAE with market input withheld |
|---|---|---:|---:|---:|---:|
| Jan-Jun | Jul-Aug | 9,671 | $222.73 | $118.74 | $159.66 |
| Jan-Aug | Sep-Oct | 9,523 | $229.10 | $97.45 | $105.46 |

Both windows guided development. The last column tests the fallback used for the December chart. Extreme misses still affect the results. On the second window, the median absolute error was $28.53 and RMSE was $630.59.

## Model choices

- `predict.py` checks IDs, dates and distances. It replaces missing or nonpositive weights with equipment medians and missing market values with the median of the last 30 training days.
- `RateModel.features` models the short-trip premium with distance, log distance and exponential decay. Separate pickup and delivery adjustments let new routes reuse known cities. Unseen cities receive a zero adjustment. The model excludes IDs, coordinates and the unstable quote signal.
- `RateModel.fit` performs ten weighted least-squares fits. The Huber threshold is $0.12 per mile. Larger residuals receive proportionally less weight. A ridge penalty of 4 shrinks coefficients except the intercept.
- `evaluate` writes metrics for both windows. Bias means prediction minus actual. `main` then refits on all labeled loads and maps the output by ID in template order.

## December forecast

Only the date changes. Weekday, time trend, progress through the month and progress through a quarter-ending month drive this curve. The data covers less than a year, so December holiday effects remain uncertain.

![December rates for Lexington to Fort Wayne](scorer_results/candidate_december.png)

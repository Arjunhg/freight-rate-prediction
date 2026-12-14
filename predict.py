from pathlib import Path

import numpy as np
import pandas as pd


def read(name):
    path = Path(name.replace("_", "-") + ".csv")
    if not path.exists():
        path = Path("data") / (name + ".csv")
    frame = pd.read_csv(path, parse_dates=["date"])
    if "load_id" in frame:
        if frame.load_id.isna().any() or not frame.load_id.is_unique:
            raise ValueError(f"Invalid IDs in {path}")
    if not frame.distance.gt(0).all() or frame.date.isna().any():
        raise ValueError(f"Invalid distance or date in {path}")
    print(path, len(frame), "missing weights", frame.weight.isna().sum(),
          "nonpositive weights", frame.weight.le(0).sum(),
          "missing market", frame.get("market_index", pd.Series(dtype=float)).isna().sum())
    return frame


class RateModel:
    """Huber regression on dollars per mile with ridge shrinkage."""

    def features(self, data):
        date = data.date.dt
        weight = data.weight.where(data.weight > 0).fillna(data.equipment.map(self.weights))
        market = data.get("market_index", pd.Series(index=data.index, dtype=float))
        miles = data.distance
        x = pd.DataFrame({
            "constant": 1.,
            "weight": (weight - 31000) / 10000,
            "market": (market.fillna(self.market) - 1) * 5,
            "trend": date.day_of_year / 100,
            "month_progress": date.day / 30,
            "quarter_end": (date.month % 3 == 0) * (date.day / 30),
            "log_miles": np.log(miles / 1000),
            "thousand_miles": miles / 1000,
            "short": np.exp(-miles / 200),
        })
        categories = data[["pickup", "delivery", "equipment"]].assign(day=date.day_of_week.astype(str))
        return x.join(pd.get_dummies(categories, dtype=float))

    def fit(self, data):
        self.weights = data.loc[data.weight > 0].groupby("equipment").weight.median()
        self.market = data.loc[data.date > data.date.max() - pd.Timedelta(days=30), "market_index"].median()
        features = self.features(data)
        self.columns = features.columns
        x = features.to_numpy(dtype=float)
        y = (data.posted_rate / data.distance).to_numpy()

        w = np.ones(len(y))
        penalty = np.eye(x.shape[1]) * 4
        penalty[0, 0] = 0
        for _ in range(10):
            weighted = x.T * w
            self.coef = np.linalg.solve(weighted @ x + penalty, weighted @ y)
            w = 0.12 / np.maximum(0.12, np.abs(y - x @ self.coef))
        return self

    def predict(self, data):
        x = self.features(data).reindex(columns=self.columns, fill_value=0)
        return (x @ self.coef) * data.distance


def evaluate(data):
    rows = []
    for month in (7, 9):
        train = data[data.date.dt.month < month]
        test = data[data.date.dt.month.between(month, month + 1)]
        assert train.date.max() < test.date.min()
        model = RateModel().fit(train)
        median = (train.posted_rate / train.distance).groupby(train.equipment).median()
        for name, pred in [
            ("Baseline", test.distance * test.equipment.map(median)),
            ("Model", model.predict(test)),
            ("Without market", model.predict(test.drop(columns="market_index"))),
        ]:
            error = pred - test.posted_rate
            rows.append(dict(start=month, train=len(train), test=len(test), model=name, mae=error.abs().mean(), rmse=np.sqrt((error**2).mean()), median_error=error.abs().median(), bias=error.mean()))
    results = pd.DataFrame(rows).round(2)
    print(results.to_string(index=False))
    results.to_csv("metrics.csv", index=False)


def main():
    data = read("train_test")
    final = read("validation")
    chart = read("december_chart_inputs")
    if not data.posted_rate.gt(0).all() or data.date.max() >= final.date.min():
        raise ValueError("Check labels and forecast dates")
    rpm = data.posted_rate / data.distance
    print("Median dollars per mile by distance")
    print(rpm.groupby(pd.cut(data.distance, [0, 300, 1000, 2000, np.inf]), observed=True).median())
    print("Monthly quote correlation with rate per mile")
    print(rpm.groupby(data.date.dt.month).corr(data.quote_signal).round(3))
    evaluate(data)
    model = RateModel().fit(data)
    template = Path("validation-predictions-template.csv")
    if not template.exists():
        template = Path("data/validation_predictions_template.csv")
    output = pd.read_csv(template)
    if not output.load_id.is_unique or set(output.load_id) != set(final.load_id):
        raise ValueError("Template does not match validation IDs")
    rates = model.predict(final).set_axis(final.load_id)
    output["predicted_rate"] = output.load_id.map(rates).round(2)
    output.to_csv("validation_predictions.csv", index=False)
    chart["predicted_rate"] = model.predict(chart).round(2)
    Path("data").mkdir(exist_ok=True)
    chart.to_csv("data/december_chart_inputs.csv", index=False)


if __name__ == "__main__":
    main()

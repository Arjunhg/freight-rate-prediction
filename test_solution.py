import unittest

import numpy as np
import pandas as pd

from predict import RateModel
from score import validate_december, validate_predictions


class SolutionTests(unittest.TestCase):
    def test_predictions(self):
        validate_predictions(pd.read_csv("validation_predictions.csv"))
        validate_december(pd.read_csv("data/december_chart_inputs.csv"))

    def test_fallbacks_do_not_learn_from_prediction_batch(self):
        train = pd.DataFrame({
            "date": pd.date_range("2025-01-01", periods=4),
            "pickup": ["A"] * 4, "delivery": ["B"] * 4,
            "weight": [20000, 30000, -100, np.nan],
            "market_index": [1., 1.1, .9, np.nan],
            "equipment": ["Dry Van"] * 4, "distance": [300, 320, 310, 325],
            "posted_rate": [720, 760, 740, 780],
        })
        model = RateModel().fit(train)
        self.assertEqual(model.weights["Dry Van"], 25000)
        self.assertEqual(model.market, 1.)
        batch = train.drop(columns=["market_index", "posted_rate"]).assign(pickup="New")
        prediction = model.predict(batch)
        self.assertTrue(prediction.gt(0).all())
        explicit = batch.iloc[[2]].assign(weight=25000, market_index=1.)
        self.assertAlmostEqual(prediction.iloc[2], model.predict(explicit).iloc[0])


if __name__ == "__main__":
    unittest.main()

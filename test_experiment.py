"""Sanity checks. Run with: python -m unittest -v"""
import unittest

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd

from experiment import *


class Checks(unittest.TestCase):
    def test_contributions_rebuild_the_score(self):
        X, y = make_data(500)
        sc = StandardScaler().fit(X)
        m = LogisticRegression().fit(sc.transform(X), y)
        total = m.intercept_[0] + contributions(m, sc, X[0]).sum()
        self.assertAlmostEqual(total, m.decision_function(sc.transform(X[:1]))[0])

    def test_run_gives_a_finite_table(self):
        table, _ = run()
        self.assertGreater(len(table), 0)
        numbers = table.select_dtypes("number").to_numpy(dtype=float)
        self.assertTrue(np.isfinite(numbers).all())


if __name__ == "__main__":
    unittest.main()

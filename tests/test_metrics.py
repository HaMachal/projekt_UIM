import unittest

import numpy as np
from sklearn.metrics import matthews_corrcoef

from utils import matice_zamen, mcc


class TestMetrics(unittest.TestCase):
    def test_matice_zamen(self):
        y = [1, 1, 0, 0, 1, 0]
        p = [1, 0, 0, 1, 1, 0]
        self.assertEqual(matice_zamen(y, p), (2, 2, 1, 1))  # tp, tn, fp, fn

    def test_mcc_shoduje_se_se_sklearn(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 2, 200)
        p = rng.integers(0, 2, 200)
        self.assertAlmostEqual(mcc(*matice_zamen(y, p)), matthews_corrcoef(y, p))

    def test_mcc_dokonala_a_nulovy_jmenovatel(self):
        self.assertAlmostEqual(mcc(5, 5, 0, 0), 1.0)
        self.assertEqual(mcc(0, 5, 0, 0), 0.0)  # model vždy predikuje 0, ve vzorku jsou jen nuly


if __name__ == "__main__":
    unittest.main()

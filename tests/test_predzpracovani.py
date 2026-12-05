import unittest

import numpy as np
import pandas as pd

from src.predzpracovani import (
    Log1pSloupce,
    VyberPriznaky,
    odstran_nizkou_kvalitu,
    odstran_outliery,
    vytvor_predzpracovani,
)


def umela_data(n=60, seed=0):
    rng = np.random.default_rng(seed)
    x = pd.DataFrame(
        {
            "kvalita": 1,
            "exsudaty_01": rng.gamma(2.0, 20.0, n),
            "ma_detekce_01": rng.integers(1, 80, n).astype(float),
            "prumer_papily": rng.normal(0.108, 0.017, n),
            "prescreening": rng.integers(0, 2, n),
        }
    )
    return x


class TestPredzpracovani(unittest.TestCase):
    def test_vyber_priznaku_zahodi_kvalitu_a_target_a_drzi_poradi(self):
        x = umela_data()
        x["target"] = 0
        v = VyberPriznaky().fit(x)
        zamichane = x[x.columns[::-1]]
        vystup = v.transform(zamichane)
        self.assertNotIn("kvalita", vystup.columns)
        self.assertNotIn("target", vystup.columns)
        self.assertEqual(list(vystup.columns), [c for c in x.columns if c not in ("kvalita", "target")])

    def test_log1p_jen_na_exsudatech_a_nan_zustava(self):
        x = umela_data(5)
        x.loc[0, "exsudaty_01"] = np.nan
        t = Log1pSloupce().fit(x)
        y = t.transform(x)
        self.assertTrue(np.isnan(y.loc[0, "exsudaty_01"]))
        np.testing.assert_allclose(y.loc[1:, "exsudaty_01"], np.log1p(x.loc[1:, "exsudaty_01"]))
        pd.testing.assert_series_equal(y["ma_detekce_01"], x["ma_detekce_01"])

    def test_odstran_outliery(self):
        x = umela_data(100)
        x.loc[7, "prumer_papily"] = 0.5  # výrazný outlier
        y = np.zeros(100, dtype=int)
        y[7] = 1
        x2, y2, n = odstran_outliery(x, y, ["prumer_papily"], prah=3.0)
        self.assertGreaterEqual(n, 1)
        self.assertEqual(len(x2), 100 - n)
        self.assertEqual(len(y2), len(x2))
        self.assertNotIn(7, x2.index)

    def test_odstran_nizkou_kvalitu(self):
        x = umela_data(10)
        x.loc[[2, 5], "kvalita"] = 0
        y = np.arange(10)
        x2, y2 = odstran_nizkou_kvalitu(x, y)
        self.assertEqual(len(x2), 8)
        self.assertEqual(y2.tolist(), [0, 1, 3, 4, 6, 7, 8, 9])

    def test_predzpracovani_nema_nan_nema_kvalitu_a_zachova_pocet_radku(self):
        x = umela_data(60)
        x.loc[3, "exsudaty_01"] = np.nan
        x.loc[10, "prumer_papily"] = np.nan
        pre = vytvor_predzpracovani(k_sousedu=5).fit(x)
        # řádek s kvalita == 0 se při testování musí zachovat
        novy = umela_data(20, seed=1)
        novy.loc[0, "kvalita"] = 0
        novy.loc[1, "ma_detekce_01"] = np.nan
        vystup = pre.transform(novy)
        self.assertEqual(vystup.shape, (20, x.shape[1] - 1))
        self.assertFalse(np.isnan(vystup).any())


if __name__ == "__main__":
    unittest.main()

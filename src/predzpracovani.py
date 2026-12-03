"""Předzpracování dat.

Kroky, které se učí z dat (a ukládají se do modelu), jsou transformery sklearn:
    1. VyberPrizanky   - zahodí sloupce kvalita a target, zafixuje pořadí sloupců
    2. Log1pSloupce    - log(1 + x) na sloupcích exsudaty_*
    3. KNNImputer      - doplnění chybějících hodnot z k nejbližších trénovacích řádků
    4. StandardScaler  - standardizace (Z-skóre) s průměrem a směrodatnou odchylkou z trénovacích dat

Odstranění řádků (kvalita == 0, outliery) se dělá jen při trénování (viz odstran_* níže),
protože při testování nesmí zmizet žádný řádek.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import KNNImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class VyberPrizanky(BaseEstimator, TransformerMixin):
    """Ponechá jen příznaky (bez sloupců kvalita a target) ve stejném pořadí jako při trénování."""

    def __init__(self, vyradit=("kvalita", "target")):
        self.vyradit = vyradit

    def fit(self, x: pd.DataFrame, y=None):
        self.prizn_ = [c for c in x.columns if c not in self.vyradit]
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        return x[self.prizn_].copy()


class Log1pSloupce(BaseEstimator, TransformerMixin):
    """Použije log(1 + x) na sloupce, jejichž název začíná daným prefixem (exsudaty_)."""

    def __init__(self, prefix="exsudaty_"):
        self.prefix = prefix

    def fit(self, x: pd.DataFrame, y=None):
        self.sloupce_ = [c for c in x.columns if c.startswith(self.prefix)]
        return self

    def transform(self, x: pd.DataFrame) -> pd.DataFrame:
        x = x.copy()
        # clip: log1p je definován pro x > -1; zápornou hodnotu (ve vstupu nečekanou) bereme jako 0
        x[self.sloupce_] = np.log1p(x[self.sloupce_].clip(lower=0))
        return x


def vytvor_predzpracovani(k_sousedu: int = 5, prefix_exsudaty: str = "exsudaty_") -> Pipeline:
    """Sestaví (ještě nenatrénované) předzpracování."""
    return Pipeline(
        [
            ("prizn", VyberPrizanky()),
            ("log", Log1pSloupce(prefix=prefix_exsudaty)),
            ("imputace", KNNImputer(n_neighbors=k_sousedu)),
            ("skalovani", StandardScaler()),
        ]
    )


def odstran_nizkou_kvalitu(x: pd.DataFrame, y: np.ndarray, sloupec: str = "kvalita"):
    """Jen pro trénování: odstraní řádky s kvalita == 0 (nedostatečná kvalita snímku)."""
    maska = (x[sloupec] == 0).to_numpy()
    return x.loc[~maska], y[~maska]


def odstran_outliery(x: pd.DataFrame, y: np.ndarray, sloupce, prah: float = 3.0):
    """Jen pro trénování: odstraní řádky, kde je |z| > prah aspoň v jednom ze sloupců.

    z = (x - průměr) / směrodatná odchylka; průměr a odchylka se počítají z předaných (trénovacích)
    dat, chybějící hodnoty se ignorují. Vrací (x, y, počet odstraněných řádků).
    """
    s = x[list(sloupce)]
    z = (s - s.mean()) / s.std()
    maska = (z.abs() > prah).any(axis=1).to_numpy()
    return x.loc[~maska], y[~maska], int(maska.sum())

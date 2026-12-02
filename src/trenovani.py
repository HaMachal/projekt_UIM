"""Trénování: příprava trénovacích dat, křížová validace a trénování finálního modelu."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.model import predikuj_tridy, vytvor_model
from src.predzpracovani import odstran_outliery, vytvor_predzpracovani
from utils import matice_zamen, mcc


def priprav_trenovani(x: pd.DataFrame, y: np.ndarray, cfg):
    """Odstraní outliery, natrénuje předzpracování a vrátí (předzpracování, x_tr, y_tr, počet odstraněných).

    Outliery se odstraňují jen z trénovacích dat; průměr a odchylka pro z-skóre vychází z nich.
    """
    x_f, y_f, n_odstraneno = odstran_outliery(x, y, cfg.OUTLIER_SLOUPCE, cfg.PRAH_Z)
    predz = vytvor_predzpracovani(cfg.K_SOUSEDU, cfg.PREFIX_EXSUDATY)
    x_t = predz.fit_transform(x_f)
    return predz, x_t, y_f, n_odstraneno


def vypocitej_mcc(y_true, y_pred) -> float:
    tp, tn, fp, fn = matice_zamen(y_true, y_pred)
    return mcc(tp, tn, fp, fn)


def krizova_validace(x: pd.DataFrame, y: np.ndarray, cfg) -> dict:
    """k-fold CV (stratifikovaná). Pro každý fold se předzpracování učí jen na jeho trénovací části.

    Vrací slovník {C: [MCC ve foldech]}. Validační část foldu se nijak neupravuje (neodstraňují se řádky).
    """
    skf = StratifiedKFold(n_splits=cfg.POCET_FOLDU, shuffle=True, random_state=cfg.SEED)
    vysledky = {c: [] for c in cfg.HODNOTY_C}
    for i_tr, i_va in skf.split(x, y):
        predz, x_t, y_t, _ = priprav_trenovani(x.iloc[i_tr], y[i_tr], cfg)
        x_v = predz.transform(x.iloc[i_va])
        for c in cfg.HODNOTY_C:
            model = vytvor_model(c).fit(x_t, y_t)
            p = predikuj_tridy(model, x_v, cfg.PRAH_KLASIFIKACE)
            vysledky[c].append(vypocitej_mcc(y[i_va], p))
    return vysledky


def vyber_nejlepsi_c(vysledky: dict) -> float:
    """C s nejvyšším průměrným MCC; při shodě nižší C (jednodušší model)."""
    return max(sorted(vysledky), key=lambda c: (np.mean(vysledky[c]), -c))

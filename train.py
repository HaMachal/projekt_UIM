"""Trénování modelu.

Postup:
    1. načtení dat, odstranění řádků s kvalita == 0 (jen v trénování)
    2. rozdělení na trénovací a odloženou testovací část (jednou)
    3. 5-fold křížová validace na trénovací části -> výběr síly regularizace C
    4. natrénování finálního modelu na celé trénovací části
    5. jednorázové ověření na odložené testovací části
    6. uložení předzpracování a modelu do složky models/

Spuštění:  python train.py
"""
import logging
import sys

import numpy as np
from sklearn.model_selection import train_test_split

import config as cfg
from dataio import nacti_data, uloz_objekt
from src.model import predikuj_tridy, vytvor_model
from src.predzpracovani import odstran_nizkou_kvalitu
from src.trenovani import krizova_validace, priprav_trenovani, vyber_nejlepsi_c
from utils import matice_zamen, mcc


def nastav_log() -> logging.Logger:
    cfg.CESTA_LOGU.parent.mkdir(parents=True, exist_ok=True)
    log = logging.getLogger("train")
    log.setLevel(logging.INFO)
    log.handlers.clear()
    for h in (logging.FileHandler(cfg.CESTA_LOGU, mode="w", encoding="utf-8"), logging.StreamHandler(sys.stdout)):
        h.setFormatter(logging.Formatter("%(message)s"))
        log.addHandler(h)
    return log


def main() -> None:
    log = nastav_log()

    # 1) data
    data = nacti_data(cfg.CESTA_DAT)
    y = data[cfg.CILOVY_SLOUPEC].to_numpy(dtype=int)
    x = data.drop(columns=[cfg.CILOVY_SLOUPEC])
    log.info(f"Načteno {len(x)} vzorků, {x.shape[1]} sloupců, chybějících hodnot: {int(x.isna().sum().sum())}")

    x, y = odstran_nizkou_kvalitu(x, y, cfg.SLOUPEC_KVALITA)
    x = x.reset_index(drop=True)
    log.info(f"Po odstranění řádků s {cfg.SLOUPEC_KVALITA} == 0: {len(x)} vzorků")

    # 2) rozdělení na trénovací a odloženou testovací část
    x_tr, x_te, y_tr, y_te = train_test_split(
        x, y, test_size=cfg.PODIL_TESTU, stratify=y, random_state=cfg.SEED
    )
    x_tr, x_te = x_tr.reset_index(drop=True), x_te.reset_index(drop=True)
    log.info(f"Trénovací část: {len(x_tr)}, odložená testovací část: {len(x_te)}")

    # 3) křížová validace
    vysledky = krizova_validace(x_tr, y_tr, cfg)
    log.info(f"\n{cfg.POCET_FOLDU}-fold křížová validace (MCC):")
    for c, v in vysledky.items():
        log.info(f"  C = {c:<7} průměr {np.mean(v):.3f}  (± {np.std(v):.3f})  foldy: {np.round(v, 3).tolist()}")
    nejlepsi_c = vyber_nejlepsi_c(vysledky)
    log.info(f"Vybráno C = {nejlepsi_c}")

    # 4) finální model na celé trénovací části
    predz, x_t, y_t, n_odstraneno = priprav_trenovani(x_tr, y_tr, cfg)
    log.info(f"Odstraněno outlierů z trénovací části (|z| > {cfg.PRAH_Z}): {n_odstraneno} řádků")
    model = vytvor_model(nejlepsi_c).fit(x_t, y_t)

    # 5) jednorázové ověření na odložené testovací části (žádné řádky se neodstraňují)
    p = predikuj_tridy(model, predz.transform(x_te), cfg.PRAH_KLASIFIKACE)
    tp, tn, fp, fn = matice_zamen(y_te, p)
    log.info(f"\nOdložená testovací část: TP={tp} TN={tn} FP={fp} FN={fn}  MCC = {mcc(tp, tn, fp, fn):.4f}")

    # volitelně: přetrénování na všech datech (vč. odložené části)
    if cfg.FINALNI_MODEL_NA_VSECH_DATECH:
        predz, x_t, y_t, n_odstraneno = priprav_trenovani(x, y, cfg)
        model = vytvor_model(nejlepsi_c).fit(x_t, y_t)
        log.info(f"Finální model přetrénován na všech {len(x)} vzorcích (odstraněno outlierů: {n_odstraneno})")

    # 6) uložení
    uloz_objekt(predz, cfg.CESTA_PREDZPRACOVANI)
    uloz_objekt({"model": model, "prah": cfg.PRAH_KLASIFIKACE, "C": nejlepsi_c}, cfg.CESTA_MODELU)
    log.info(f"Uloženo: {cfg.CESTA_PREDZPRACOVANI.name}, {cfg.CESTA_MODELU.name}")


if __name__ == "__main__":
    main()

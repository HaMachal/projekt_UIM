"""Načítání dat a ukládání/načítání natrénovaných objektů."""
from pathlib import Path

import joblib
import pandas as pd


def nacti_data(cesta) -> pd.DataFrame:
    """Načte CSV (oddělovač ',', UTF-8, desetinná tečka)."""
    return pd.read_csv(cesta, sep=",", encoding="utf-8")


def uloz_objekt(objekt, cesta) -> None:
    """Uloží objekt (model, předzpracování) do souboru; vytvoří složku, pokud chybí."""
    cesta = Path(cesta)
    cesta.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(objekt, cesta)


def nacti_objekt(cesta):
    """Načte dříve uložený objekt."""
    return joblib.load(cesta)

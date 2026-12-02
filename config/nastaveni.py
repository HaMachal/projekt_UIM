"""Nastavení projektu: cesty, rozdělení dat, předzpracování a model."""
from pathlib import Path

# --- cesty (relativně ke složce projektu) ---
SLOZKA = Path(__file__).resolve().parent.parent
CESTA_DAT = SLOZKA / "data" / "train.csv"
CESTA_PREDZPRACOVANI = SLOZKA / "models" / "predzpracovani.joblib"
CESTA_MODELU = SLOZKA / "models" / "model.joblib"
CESTA_LOGU = SLOZKA / "logs" / "train.log"

# --- data ---
CILOVY_SLOUPEC = "target"
SLOUPEC_KVALITA = "kvalita"        # řádky s kvalita == 0 se při trénování vyřadí; sloupec se zahazuje vždy
SEED = 42
PODIL_TESTU = 0.2                  # odložená testovací část (použije se jen jednou, na konci)
POCET_FOLDU = 5                    # k-fold křížová validace na trénovací části

# --- předzpracování ---
PREFIX_EXSUDATY = "exsudaty_"      # na tyto sloupce se použije log1p
K_SOUSEDU = 4                      # k-NN imputace chybějících hodnot
OUTLIER_SLOUPCE = ["prumer_papily", "vzdalenost_makula_papila"]
PRAH_Z = 3.0                       # řádek se v trénování odstraní, když |z| > PRAH_Z

# --- model (logistická regrese) ---
HODNOTY_C = [300]   # mřížka pro ladění síly regularizace
PRAH_KLASIFIKACE = 0.64
FINALNI_MODEL_NA_VSECH_DATECH = False        # True = po ověření přetrénovat na celé trénovací sadě i s odloženou částí

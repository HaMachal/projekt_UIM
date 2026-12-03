"""Model: logistická regrese (jeden neuron se sigmoidou, binární křížová entropie, L2 regularizace)."""
import numpy as np
from sklearn.linear_model import LogisticRegression


def vytvor_model(c: float) -> LogisticRegression:
    """c je převrácená síla regularizace: menší c = silnější penalizace velkých vah."""
    return LogisticRegression(C=c, max_iter=5000)


def predikuj_tridy(model: LogisticRegression, x, prah: float = 0.5) -> np.ndarray:
    """Pravděpodobnost třídy 1 převede na třídu 0/1 podle prahu."""
    return (model.predict_proba(x)[:, 1] > prah).astype(int)

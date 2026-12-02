"""Matice záměn a Matthewsův korelační koeficient (MCC)."""
import numpy as np


def matice_zamen(y_true, y_pred):
    """Vrátí (tp, tn, fp, fn) pro binární klasifikaci s třídami 0/1."""
    y_true = np.asarray(y_true).astype(int).ravel()
    y_pred = np.asarray(y_pred).astype(int).ravel()
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, tn, fp, fn


def mcc(tp, tn, fp, fn):
    """MCC = (TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN)); při nulovém jmenovateli 0."""
    jmenovatel = np.sqrt(float(tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if jmenovatel == 0:
        return 0.0
    return float((tp * tn - fp * fn) / jmenovatel)

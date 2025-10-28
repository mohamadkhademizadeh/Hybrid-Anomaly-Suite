from sklearn.metrics import roc_auc_score
import numpy as np

def auroc(scores, labels):
    # scores: higher = more anomalous
    y = np.array(labels).astype(int)
    s = np.array(scores).astype(float)
    if len(set(y)) < 2:
        return float('nan')
    return float(roc_auc_score(y, s))

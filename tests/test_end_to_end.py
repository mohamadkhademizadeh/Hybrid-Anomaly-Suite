import numpy as np
from backends.patchcore.core import kcenter_greedy

def test_kcenter_unique():
    X = np.random.rand(100, 8)
    idx = kcenter_greedy(X, budget=10)
    assert len(idx) == 10 and len(set(idx)) == 10

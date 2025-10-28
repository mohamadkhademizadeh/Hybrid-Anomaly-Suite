import numpy as np
import torch, torch.nn.functional as F
from sklearn.neighbors import NearestNeighbors
from scipy.spatial.distance import cdist

def _concat_resize(feat_dict, out_h, out_w):
    ups = []
    for k, f in feat_dict.items():
        ups.append(F.interpolate(f, size=(out_h, out_w), mode='bilinear', align_corners=False))
    return torch.cat(ups, dim=1)

def _l2_norm(x, dim=1, eps=1e-10):
    return x / (torch.norm(x, p=2, dim=dim, keepdim=True) + eps)

def feats_to_embeddings(feats, normalize=True):
    sizes = [f.shape[-2:] for f in feats.values()]
    H, W = sizes[-1]
    Z = _concat_resize(feats, H, W)
    if normalize:
        Z = _l2_norm(Z, dim=1)
    B, C, H, W = Z.shape
    Z = Z.permute(0,2,3,1).reshape(B*H*W, C).contiguous()
    return Z, (H, W)

def kcenter_greedy(X, budget, seed=7):
    rng = np.random.default_rng(seed)
    N = X.shape[0]
    if budget >= N:
        return np.arange(N)
    centers = [rng.integers(0, N)]
    dist = cdist(X, X[centers], metric='euclidean').squeeze(-1)
    for _ in range(1, budget):
        idx = np.argmax(dist)
        centers.append(idx)
        dist = np.minimum(dist, cdist(X, X[[idx]], metric='euclidean').squeeze(-1))
    return np.array(centers, dtype=int)

class PatchCore:
    def __init__(self, k=5, coreset_fraction=0.1):
        self.k = k
        self.coreset_fraction = coreset_fraction
        self.bank = None
        self.nn = None

    def build(self, embedding_list):
        X = torch.cat(embedding_list, dim=0).cpu().numpy()
        budget = max(1, int(len(X) * self.coreset_fraction))
        idx = kcenter_greedy(X, budget, seed=7)
        Xc = X[idx]
        from sklearn.neighbors import NearestNeighbors
        self.nn = NearestNeighbors(n_neighbors=self.k).fit(Xc)
        self.bank = Xc

    def score(self, Z):
        dists, _ = self.nn.kneighbors(Z.cpu().numpy(), n_neighbors=self.k, return_distance=True)
        return dists.mean(axis=1)  # numpy vector

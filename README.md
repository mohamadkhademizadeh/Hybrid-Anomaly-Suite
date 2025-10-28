# Hybrid-Anomaly-Suite

One toolkit to **train, evaluate, and compare** two complementary visual anomaly detectors:

- **PatchCore** (feature-space KNN on patch embeddings; coreset) — fast, strong on textures.
- **DifferNet** (normalizing-flow likelihood over CNN features) — generative, probabilistic.

Includes a **Streamlit Benchmark Studio** for side-by-side heatmaps and a small test harness.

---

## Quickstart

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# Prepare data (folder-of-images or a root with class subfolders)
# For unsupervised AD, put normal images under data/normals and evaluation under data/test

# Train PatchCore (build memory bank from normals)
python scripts/train.py --method patchcore --train_dir data/normals --out memory/patchcore_bank.pkl

# Train DifferNet (normal images only)
python scripts/train.py --method differnet --train_dir data/normals --out models/differnet.pt

# Evaluate on a mixed folder (normal+defect)
python scripts/eval.py --method patchcore --data_dir data/test --bank memory/patchcore_bank.pkl --out out/pc
python scripts/eval.py --method differnet --data_dir data/test --model models/differnet.pt --out out/dn

# Launch the Benchmark Studio
streamlit run app/benchmark_app.py
```

---

## Repo Layout

```
Hybrid-Anomaly-Suite/
├── app/
│   └── benchmark_app.py
├── backends/
│   ├── patchcore/
│   │   ├── backbone.py
│   │   ├── core.py
│   │   └── viz.py
│   └── differnet/
│       ├── flow.py
│       ├── train_utils.py
│       └── dataset.py
├── configs/
│   └── bench.yaml
├── memory/
├── models/
├── scripts/
│   ├── train.py
│   └── eval.py
├── utils/
│   ├── data.py
│   ├── metrics.py
│   └── common.py
├── tests/
│   └── test_end_to_end.py
├── requirements.txt
└── README.md
```

---

## Notes
- Backbones default to **ResNet-50** (PatchCore) and **ResNet-18** (DifferNet), configurable via `configs/bench.yaml`.
- This suite focuses on **clarity** and **reproducibility** for portfolio/demo use.

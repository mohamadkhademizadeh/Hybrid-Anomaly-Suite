import streamlit as st
import yaml, os, glob, numpy as np, torch, torchvision.transforms as T
from PIL import Image
from utils.common import read_rgb, resize_long
from backends.patchcore.backbone import FeatureExtractor as PCBackbone
from backends.patchcore.core import PatchCore, feats_to_embeddings
from backends.patchcore.viz import heatmap_from_scores, overlay_heatmap
from backends.differnet.flow import RealNVP
from backends.differnet.train_utils import build_backbone as DNBackbone, extract_flat

st.set_page_config(page_title="Hybrid Anomaly Suite — Benchmark Studio", layout="wide")
st.title("🧪 Hybrid Anomaly Suite — PatchCore vs DifferNet")

with open('configs/bench.yaml','r') as f:
    CFG = yaml.safe_load(f)

normals_dir = st.sidebar.text_input("Normals (train)", CFG['data']['normals'])
test_dir = st.sidebar.text_input("Test (eval)", CFG['data']['test'])
pc_bank = st.sidebar.text_input("PatchCore bank", "memory/patchcore_bank.pkl")
dn_model = st.sidebar.text_input("DifferNet model", "models/differnet.pt")

col1, col2 = st.columns(2)
img_path = st.selectbox("Pick an image from test set", glob.glob(os.path.join(test_dir, "*.*")))

if st.button("Run Both Methods") and img_path:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    img = Image.open(img_path).convert('RGB')

    # PatchCore
    pc = torch.load(pc_bank, map_location='cpu')
    pc_net = PCBackbone(layers=tuple(CFG['patchcore']['layers'])).to(device).eval()
    preprocess = T.Compose([T.ToTensor(), T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])
    x = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        feats = pc_net(x)
        Z, hw = feats_to_embeddings(feats, normalize=True)
    s = pc.score(Z)
    pc_score = float(np.max(s))
    heat = heatmap_from_scores(hw, s, sigma=4)
    overlay = overlay_heatmap(np.array(img), heat, alpha=0.5)

    # DifferNet
    dn_bb, d = DNBackbone()
    flow = RealNVP(d, n_blocks=int(CFG['differnet']['flow_blocks']), hidden=int(CFG['differnet']['hidden'])).to(device)
    flow.load_state_dict(torch.load(dn_model, map_location=device).get('flow', torch.load(dn_model, map_location=device)))
    flow.eval(); dn_bb = dn_bb.to(device).eval()
    px = T.Compose([T.Resize((int(CFG['differnet']['img_size']), int(CFG['differnet']['img_size']))),
                    T.ToTensor(), T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])(img).unsqueeze(0).to(device)
    with torch.no_grad():
        f = extract_flat(dn_bb, px)
        z, log_px = flow(f)
    dn_score = float((-log_px).item())

    with col1:
        st.subheader("PatchCore")
        st.image(overlay, use_column_width=True, caption=f"Score: {pc_score:.4f}")
    with col2:
        st.subheader("DifferNet")
        st.image(img, use_column_width=True, caption=f"NLL: {dn_score:.4f}")
else:
    st.info("Set paths, pick an image, then click **Run Both Methods**.")

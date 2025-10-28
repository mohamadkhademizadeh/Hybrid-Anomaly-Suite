import argparse, os, yaml, glob, numpy as np, cv2, torch, torchvision.transforms as T
from PIL import Image
from utils.common import read_rgb, resize_long
from utils.metrics import auroc

from backends.patchcore.backbone import FeatureExtractor as PCBackbone
from backends.patchcore.core import PatchCore, feats_to_embeddings
from backends.patchcore.viz import heatmap_from_scores, overlay_heatmap

from backends.differnet.flow import RealNVP
from backends.differnet.train_utils import build_backbone as DNBackbone, extract_flat

def eval_patchcore(data_dir, bank_path, out_dir, cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    pc = torch.load(bank_path, map_location='cpu')
    net = PCBackbone(layers=tuple(cfg['patchcore']['layers'])).to(device).eval()
    preprocess = T.Compose([T.ToTensor(), T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])
    os.makedirs(out_dir, exist_ok=True)
    scores=[]; labels=[]
    for p in glob.glob(os.path.join(data_dir, "*.*")):
        img = Image.open(p).convert('RGB')
        x = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            feats = net(x)
            Z, hw = feats_to_embeddings(feats, normalize=True)
        s = pc.score(Z)
        score = float(np.max(s))
        scores.append(score)
        labels.append(1 if "defect" in os.path.basename(p).lower() else 0)  # heuristic label
        heat = heatmap_from_scores(hw, s, sigma=4)
        overlay = overlay_heatmap(np.array(img), heat, alpha=0.5)[..., ::-1]  # RGB->BGR
        name = os.path.splitext(os.path.basename(p))[0]
        cv2.imwrite(os.path.join(out_dir, f"{name}_pc.png"), overlay)
    print("[PatchCore] AUROC (heuristic labels):", auroc(scores, labels))

def eval_differnet(data_dir, model_path, out_dir, cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    backbone, d = DNBackbone()
    flow = RealNVP(d, n_blocks=int(cfg['differnet']['flow_blocks']), hidden=int(cfg['differnet']['hidden'])).to(device)
    flow.load_state_dict(torch.load(model_path, map_state_dict=False, map_location=device).get('flow', torch.load(model_path, map_location=device)))
    flow.eval(); backbone=backbone.to(device).eval()
    preprocess = T.Compose([T.Resize((int(cfg['differnet']['img_size']), int(cfg['differnet']['img_size']))),
                            T.ToTensor(), T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])
    os.makedirs(out_dir, exist_ok=True)
    scores=[]; labels=[]
    for p in glob.glob(os.path.join(data_dir, "*.*")):
        img = Image.open(p).convert('RGB')
        x = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            f = extract_flat(backbone, x)
            z, log_px = flow(f)
        score = float((-log_px).item())
        scores.append(score)
        labels.append(1 if "defect" in os.path.basename(p).lower() else 0)
        name = os.path.splitext(os.path.basename(p))[0]
        with open(os.path.join(out_dir, f"{name}_dn.txt"), "w") as ftxt:
            ftxt.write(str(score))
    print("[DifferNet] AUROC (heuristic labels):", auroc(scores, labels))

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["patchcore","differnet"], required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bank", default="memory/patchcore_bank.pkl")
    ap.add_argument("--model", default="models/differnet.pt")
    ap.add_argument("--config", default="configs/bench.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config,'r'))
    if args.method == "patchcore":
        eval_patchcore(args.data_dir, args.bank, args.out, cfg)
    else:
        eval_differnet(args.data_dir, args.model, args.out, cfg)

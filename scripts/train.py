import argparse, os, yaml, torch, torchvision.transforms as T
from PIL import Image
from utils.common import read_rgb, resize_long

from backends.patchcore.backbone import FeatureExtractor as PCBackbone
from backends.patchcore.core import PatchCore, feats_to_embeddings
from backends.differnet.flow import RealNVP
from backends.differnet.train_utils import build_backbone as DNBackbone, extract_flat
from backends.differnet.dataset import ImageFolderFlat

def train_patchcore(train_dir, out_path, cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = PCBackbone(layers=tuple(cfg['patchcore']['layers'])).to(device).eval()
    preprocess = T.Compose([T.ToTensor(), T.Normalize(mean=[0.485,0.456,0.406], std=[0.229,0.224,0.225])])
    embeds = []
    import glob, os
    for p in glob.glob(os.path.join(train_dir, "*.*")):
        img = Image.open(p).convert('RGB')
        x = preprocess(img).unsqueeze(0).to(device)
        with torch.no_grad():
            feats = net(x)
            Z, _ = feats_to_embeddings(feats, normalize=True)
        embeds.append(Z.cpu())
    pc = PatchCore(k=int(cfg['patchcore']['k']), coreset_fraction=float(cfg['patchcore']['coreset_fraction']))
    pc.build(embeds)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save(pc, out_path)
    print("Saved PatchCore bank ->", out_path)

def train_differnet(train_dir, out_path, cfg):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ds = ImageFolderFlat(train_dir, img_size=int(cfg['differnet']['img_size']))
    from torch.utils.data import DataLoader
    dl = DataLoader(ds, batch_size=16, shuffle=True, num_workers=2)
    backbone, d = DNBackbone()
    flow = RealNVP(d, n_blocks=int(cfg['differnet']['flow_blocks']), hidden=int(cfg['differnet']['hidden'])).to(device)
    backbone = backbone.to(device).eval()
    opt = torch.optim.AdamW(flow.parameters(), lr=1e-3, weight_decay=1e-4)
    for epoch in range(10):
        flow.train(); tot=0; n=0
        for x, _ in dl:
            x=x.to(device)
            with torch.no_grad():
                f = extract_flat(backbone, x)
            z, log_px = flow(f)
            loss = -log_px.mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item()*x.size(0); n+=x.size(0)
        print(f"[DN] epoch {epoch+1} nll={tot/max(1,n):.4f}")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    torch.save({'flow': flow.state_dict()}, out_path)
    print("Saved DifferNet model ->", out_path)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["patchcore","differnet"], required=True)
    ap.add_argument("--train_dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/bench.yaml")
    args = ap.parse_args()
    cfg = yaml.safe_load(open(args.config,'r'))
    if args.method == "patchcore":
        train_patchcore(args.train_dir, args.out, cfg)
    else:
        train_differnet(args.train_dir, args.out, cfg)

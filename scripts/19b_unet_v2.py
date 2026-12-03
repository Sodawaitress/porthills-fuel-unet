#==========================
# 19 | U-Net (ResNet-34 encoder, ImageNet weights) on 0.625 m R G B NIR + CHM; 1 km block split; predict map
#==========================
# run:  python3 scripts/19_unet.py                      (main run: lr 3e-4, with CHM, 30 epochs)
#       python3 scripts/19_unet.py --no-chm --name unet_nochm   (comparison run without height)
import argparse
import json
import time
from pathlib import Path
import numpy as np
import rasterio
from rasterio.warp import reproject, Resampling
import torch
import torch.nn.functional as F
import segmentation_models_pytorch as smp

ap = argparse.ArgumentParser()
ap.add_argument("--lr", type=float, default=3e-4)
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--steps", type=int, default=125)            # batches per epoch (125 x 16 = 2000 patches)
ap.add_argument("--no-chm", action="store_true")
ap.add_argument("--name", default="unet_v2")
ap.add_argument("--input"); ap.add_argument("--labels"); ap.add_argument("--chm")
ap.add_argument("--weights", default="imagenet")              # "none" for an offline test
a = ap.parse_args()

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw_veg"
INP = Path(a.input) if a.input else RAW / "unet_input_0p625m.tif"
LAB = Path(a.labels) if a.labels else RAW / "labels_v2_0p625m.tif"
CHM = Path(a.chm) if a.chm else RAW / "chm_2015dsm_2019dem_1m.tif"
OUT = RAW / a.name
OUT.mkdir(exist_ok=True)
NAMES, NC, IGN, P, BS = ["G", "S1", "S2", "Pine", "H"], 5, 255, 256, 16
dev = "mps" if torch.backends.mps.is_available() else "cpu"
rng = np.random.default_rng(2017)
torch.manual_seed(2017)

with rasterio.open(INP) as s:
    X, prof = s.read(), s.profile
y = rasterio.open(LAB).read(1)
if a.no_chm:
    X = X[:4]
C, H, W = X.shape
BLK = int(round(1000 / abs(prof["transform"].a)))           # pixels per 1 km block
rb, cb = np.arange(H) // BLK, np.arange(W) // BLK
nbr, nbc = rb[-1] + 1, cb[-1] + 1
print(f"device {dev}   input {C} x {H} x {W}   1 km blocks {nbr} x {nbc}")

# ---- 1. split: ~20% of 1 km blocks for validation, every class >= 10% of its labels in validation
cnt = np.zeros((nbr, nbc, NC), int)
for i in range(nbr):
    for j in range(nbc):
        yy = y[i * BLK:(i + 1) * BLK, j * BLK:(j + 1) * BLK]
        cnt[i, j] = [(yy == k).sum() for k in range(NC)]
has = cnt.sum(2) > 0
cand = np.argwhere(has)
for _ in range(500):
    pick = cand[rng.choice(len(cand), size=max(1, len(cand) // 5), replace=False)]
    vgrid = np.zeros((nbr, nbc), bool); vgrid[pick[:, 0], pick[:, 1]] = True
    share = cnt[vgrid].sum(0) / np.maximum(cnt.sum((0, 1)), 1)
    if share.min() >= 0.10:
        break
isval = vgrid[rb[:, None], cb[None, :]]
print("validation blocks", vgrid.sum(), "of", has.sum(), "  share of labels per class:", share.round(2))

# ---- 2. patch centres: per split and class, up to 3000 random labelled pixels per block
def centres(val):
    out = [[] for _ in range(NC)]
    for i, j in np.argwhere(has & (vgrid == val)):
        yy = y[i * BLK:(i + 1) * BLK, j * BLK:(j + 1) * BLK]
        for k in range(NC):
            r, c = np.nonzero(yy == k)
            if r.size:
                s = rng.choice(r.size, size=min(3000, r.size), replace=False)
                out[k].append(np.c_[r[s] + i * BLK, c[s] + j * BLK])
    return [np.concatenate(o) if o else np.zeros((0, 2), int) for o in out]
ctr_tr, ctr_va = centres(False), centres(True)

def patch(rc, val, aug):
    r0 = int(np.clip(rc[0] - P // 2, 0, H - P)); c0 = int(np.clip(rc[1] - P // 2, 0, W - P))
    x = X[:, r0:r0 + P, c0:c0 + P].astype("float32")
    t = y[r0:r0 + P, c0:c0 + P].copy()
    t[isval[r0:r0 + P, c0:c0 + P] != val] = IGN               # never learn from the other split
    if aug:
        k = rng.integers(4); x, t = np.rot90(x, k, (1, 2)), np.rot90(t, k)
        if rng.random() < 0.5: x, t = x[:, :, ::-1], t[:, ::-1]
        x[:4] = np.clip(x[:4] * rng.uniform(0.9, 1.1) + rng.uniform(-10, 10), 0, 255)   # colour jitter, not CHM
    return (x / 255 - 0.5) / 0.25, np.ascontiguousarray(t)

def batch(ctr, val, aug, n=BS):
    ks = rng.choice([k for k in range(NC) if len(ctr[k])], size=n)          # class-balanced centres
    xs, ts = zip(*[patch(ctr[k][rng.integers(len(ctr[k]))], val, aug) for k in ks])
    return torch.from_numpy(np.stack(xs).copy()).to(dev), torch.from_numpy(np.stack(ts).astype("int64")).to(dev)

vbatches = [batch(ctr_va, True, False) for _ in range(20)]                   # fixed: 320 validation patches

# ---- KT4 reference cells (ERST619, 30 m, aerial-checked): independent set to choose the best epoch
import pandas as pd
KT4 = {"pasture": 0, "gorse_broom": 1, "broadleaf_scrub": 2, "exotic_pine": 3}   # cleared_pine: 2016 harvest, skip
kt = pd.read_csv(ROOT / "data/external/A3_reference_cells.csv")   # ERST619 KT4 reference cells (see README)
kt = kt[kt.use_A3 & kt.FuelClass.isin(KT4)]
inv = ~prof["transform"]
kt_x, kt_y = [], []
for _, q in kt.iterrows():
    c, r = inv * (q.NZTM_X, q.NZTM_Y)
    r, c = int(r), int(c)
    if P // 2 <= r < H - P // 2 and P // 2 <= c < W - P // 2:
        kt_x.append(X[:, r - P // 2:r + P // 2, c - P // 2:c + P // 2]); kt_y.append(KT4[q.FuelClass])
kt_x = torch.from_numpy((np.stack(kt_x).astype("float32") / 255 - 0.5) / 0.25)
kt_y = np.array(kt_y)
print("KT4 cells for epoch selection:", len(kt_y), np.bincount(kt_y, minlength=NC))

def eval_kt4():
    """macro F1 on KT4 cells: majority class of the central 30 m (48 px) of each patch."""
    model.eval(); pred = []
    with torch.no_grad():
        for i in range(0, len(kt_y), 16):
            out = model(kt_x[i:i + 16].to(dev))[:, :, P // 2 - 24:P // 2 + 24, P // 2 - 24:P // 2 + 24]
            pred += [np.bincount(o.argmax(0).cpu().numpy().ravel(), minlength=NC).argmax() for o in out]
    model.train()
    cm = np.bincount(kt_y * NC + np.array(pred), minlength=NC * NC).reshape(NC, NC)
    f1 = 2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)
    return f1[:4].mean(), f1                                     # H not in KT4 set


# ---- 3. model, loss (mild class weights 1/sqrt(freq)), optimiser
freq = np.array([(y[~isval] == k).sum() for k in range(NC)], float); freq /= freq.sum()
wt = 1 / np.sqrt(freq); wt /= wt.mean()
print("class weights", dict(zip(NAMES, wt.round(2))))
model = smp.Unet("resnet34", encoder_weights=None if a.weights == "none" else a.weights,
                 in_channels=C, classes=NC).to(dev)
opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs * a.steps)
lossf = torch.nn.CrossEntropyLoss(weight=torch.tensor(wt, dtype=torch.float32, device=dev), ignore_index=IGN)

def evaluate():
    model.eval(); cm = np.zeros((NC, NC), int)
    with torch.no_grad():
        for xb, tb in vbatches:
            pr = model(xb).argmax(1)
            m = tb != IGN
            cm += np.bincount((tb[m] * NC + pr[m]).cpu().numpy(), minlength=NC * NC).reshape(NC, NC)
    model.train()
    f1 = 2 * np.diag(cm) / np.maximum(cm.sum(0) + cm.sum(1), 1)
    return f1.mean(), f1, cm

# ---- 4. train, keep the epoch with the best validation macro F1
log, best, t0 = [], -1, time.time()
for ep in range(1, a.epochs + 1):
    tl = 0
    for _ in range(a.steps):
        xb, tb = batch(ctr_tr, False, True)
        loss = lossf(model(xb), tb)
        opt.zero_grad(); loss.backward(); opt.step(); sched.step(); tl += loss.item()
    mf1, f1, cm = evaluate()
    kf1, kf = eval_kt4()
    log.append({"epoch": ep, "loss": tl / a.steps, "val_macroF1": mf1, "kt4_macroF1": kf1, **dict(zip(NAMES, f1.round(3)))})
    print(f"          KT4 macro F1 {kf1:.3f}  " + " ".join(f"{n} {v:.2f}" for n, v in zip(NAMES[:4], kf)))
    if kf1 > best:
        best = kf1; torch.save(model.state_dict(), OUT / "best.pt"); best_cm = cm
    el = time.time() - t0
    print(f"epoch {ep:2d}  loss {tl / a.steps:.3f}  val macro F1 {mf1:.3f}  "
          + " ".join(f"{n} {v:.2f}" for n, v in zip(NAMES, f1)) + f"   {el / 60:.1f} min (ETA {el / ep * (a.epochs - ep) / 60:.0f} min)")
json.dump(log, open(OUT / "log.json", "w"), indent=1)
print(f"best KT4 macro F1 {best:.3f}\nconfusion (rows = label, cols = predicted):\n{best_cm}")

# ---- 5. predict the whole box (512 px tiles, 32 px overlap margin), mask where there is no LiDAR
model.load_state_dict(torch.load(OUT / "best.pt", map_location=dev)); model.eval()
pad, T = 32, 512; S = T - 2 * pad
Xp = np.pad(X, ((0, 0), (pad, pad + T), (pad, pad + T)), mode="reflect")
cls, conf = np.full((H, W), IGN, "uint8"), np.zeros((H, W), "uint8")
with torch.no_grad():
    for r0 in range(0, H, S):
        for c0 in range(0, W, S):
            xb = torch.from_numpy(((Xp[:, r0:r0 + T, c0:c0 + T].astype("float32") / 255 - 0.5) / 0.25)[None]).to(dev)
            p = torch.softmax(model(xb), 1)[0, :, pad:pad + S, pad:pad + S].cpu().numpy()
            h, w = min(S, H - r0), min(S, W - c0)
            cls[r0:r0 + h, c0:c0 + w] = p.argmax(0)[:h, :w]
            conf[r0:r0 + h, c0:c0 + w] = (p.max(0) * 100).round()[:h, :w]
lidar = np.zeros((H, W), "uint8")
with rasterio.open(CHM) as s:
    reproject((~s.read(1, masked=True).mask).astype("uint8"), lidar, src_transform=s.transform, src_crs=s.crs,
              dst_transform=prof["transform"], dst_crs=prof["crs"], resampling=Resampling.nearest)
if not a.no_chm:                                    # height model: no prediction where there is no LiDAR
    cls[lidar == 0] = IGN; conf[lidar == 0] = 0
prof.update(count=2, dtype="uint8", nodata=IGN)
with rasterio.open(OUT / f"{a.name}_2016_0p625m.tif", "w", **prof) as d:
    d.write(cls, 1); d.write(conf, 2)
    d.set_band_description(1, "class 0-4 (G,S1,S2,PINE,H)"); d.set_band_description(2, "confidence %")
print(f"saved {OUT / (a.name + '_2016_0p625m.tif')}   total {(time.time() - t0) / 60:.1f} min")

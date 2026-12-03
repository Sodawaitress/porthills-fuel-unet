#==========================
# 17 | Random forest baseline at 1.25 m: GridSearchCV + GroupKFold (1 km blocks), predict map
#==========================
from pathlib import Path
import time
import numpy as np
import rasterio
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV, GroupKFold, cross_val_predict
from sklearn.metrics import classification_report, confusion_matrix

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw_veg"
USE = ["R", "G", "B", "NIR", "NDVI", "tex3", "tex7", "chm_mean", "chm_max"]   # YI_spr left out (44% missing)
NAMES = ["G", "S1", "S2", "Pine", "H"]
PER_CLASS, RES = 15000, 1.25
rng = np.random.default_rng(2017)

with rasterio.open(RAW / "features_1p25m.tif") as s:
    bands = list(s.descriptions)
    X = s.read([bands.index(n) + 1 for n in USE])            # (9, H, W)
    prof = s.profile
y = rasterio.open(RAW / "labels_v2_1p25m.tif").read(1)
nb, H, W = X.shape

# 1 km block id for every pixel (for grouped cross-validation)
blk = (np.arange(H)[:, None] * RES // 1000).astype(int) * 100 + (np.arange(W)[None, :] * RES // 1000).astype(int)

# sample up to 15000 labelled pixels per class
idx = np.concatenate([rng.choice(np.flatnonzero(y.ravel() == k),
                                 size=min(PER_CLASS, (y == k).sum()), replace=False) for k in range(5)])
Xs, ys, gs = X.reshape(nb, -1)[:, idx].T, y.ravel()[idx], blk.ravel()[idx]
print("training pixels per class:", np.bincount(ys), "  1 km blocks:", len(np.unique(gs)))

# grid search, folds = groups of 1 km blocks, score = macro F1
grid = {"max_depth": [None, 20], "min_samples_leaf": [1, 5, 20], "max_features": ["sqrt", 0.5]}
t = time.time()
gs_cv = GridSearchCV(RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=0),
                     grid, scoring="f1_macro", cv=GroupKFold(n_splits=5), n_jobs=1)
gs_cv.fit(Xs, ys, groups=gs)
print(f"grid search {time.time() - t:.0f} s   best {gs_cv.best_params_}   macro F1 {gs_cv.best_score_:.3f}")

# per-class agreement with the labels (grouped CV, NOT true accuracy)
pred = cross_val_predict(gs_cv.best_estimator_, Xs, ys, groups=gs, cv=GroupKFold(n_splits=5))
print(classification_report(ys, pred, target_names=NAMES, digits=3))
print("confusion (rows = label, cols = predicted):\n", confusion_matrix(ys, pred))
rf = gs_cv.best_estimator_
for n, v in sorted(zip(USE, rf.feature_importances_), key=lambda a: -a[1]):
    print(f"  importance {n:9s} {v:.3f}")

# predict the whole box where all features exist, row blocks to save memory
cls = np.full((H, W), 255, "uint8"); conf = np.zeros((H, W), "uint8")
for r0 in range(0, H, 500):
    xb = X[:, r0:r0 + 500].reshape(nb, -1).T
    ok = ~np.isnan(xb).any(axis=1)
    if ok.any():
        p = rf.predict_proba(xb[ok])
        c, q = np.full(len(xb), 255, "uint8"), np.zeros(len(xb), "uint8")
        c[ok], q[ok] = p.argmax(1), (p.max(1) * 100).round()
        cls[r0:r0 + 500], conf[r0:r0 + 500] = c.reshape(-1, W), q.reshape(-1, W)
prof.update(count=2, dtype="uint8", nodata=255)
with rasterio.open(RAW / "rf_v2_1p25m.tif", "w", **prof) as d:
    d.write(cls, 1); d.write(conf, 2)
    d.set_band_description(1, "class 0-4 (G,S1,S2,PINE,H)"); d.set_band_description(2, "confidence %")
print(f"saved rf_v2_1p25m.tif   total {time.time() - t:.0f} s")

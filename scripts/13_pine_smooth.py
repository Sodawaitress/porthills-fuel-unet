#==========================
# 13 | LCDB 71 classes at 10 m (P2 / P1 / bare / H) + 5x5 majority filter
#==========================
from pathlib import Path
import numpy as np
import rasterio
from scipy.ndimage import uniform_filter

ROOT = Path(__file__).resolve().parents[1]
IN = ROOT / "data/raw_veg/pine_10m_p95_cover_loss.tif"
OUT = ROOT / "data/raw_veg/pine_10m_classes_smoothed.tif"
NAMES = {1: "P2 closed pine", 2: "P1 young/open pine", 3: "bare, no Hansen",
         4: "H harvest 2013-15", 5: "harvest 2016"}

with rasterio.open(IN) as s:
    p95, cover, loss = s.read().astype("float32")
    prof = s.profile

# 1. rules (thresholds set 11-20)
cls = np.zeros(p95.shape, "uint8")                       # 0 = not LCDB 71 / no LiDAR
ok = ~np.isnan(p95)
cls[ok] = 2                                              # default P1
cls[ok & (p95 >= 10) & (cover >= 0.7)] = 1               # P2 closed
cls[ok & (p95 < 2)] = 3                                  # no trees
cls[ok & (loss >= 13) & (loss <= 15)] = 4                # Hansen harvest, not smoothed
cls[ok & (loss == 16)] = 5

# 2. 5x5 majority vote among classes 1-3 only (Hansen cells and non-71 cells don't vote)
vote = np.isin(cls, [1, 2, 3])
counts = np.stack([uniform_filter(((cls == k) & vote).astype("float32"), size=5)
                   for k in (1, 2, 3)])                  # share of each class in the 5x5 window
best = counts.argmax(axis=0) + 1
own = np.take_along_axis(counts, (np.clip(cls, 1, 3) - 1)[None].astype(int), axis=0)[0]
keep = own >= counts.max(axis=0) - 1e-6                  # tie -> keep original class
smooth = cls.copy()
smooth[vote & ~keep] = best[vote & ~keep]

# 3. areas before / after (one 10 m cell = 0.01 ha)
print("class                      before ha  after ha  change")
for k, n in NAMES.items():
    b, a = (cls == k).sum() / 100, (smooth == k).sum() / 100
    print(f"{k} {n:22s} {b:9.0f} {a:9.0f}  {(a - b) / max(b, 1) * 100:+5.1f}%")
print(f"cells changed: {(smooth != cls).sum() / vote.sum() * 100:.1f}% of voting cells")

prof.update(count=1, dtype="uint8", nodata=0)
with rasterio.open(OUT, "w", **prof) as d:
    d.write(smooth, 1)
print("saved:", OUT)
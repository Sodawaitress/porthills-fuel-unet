#==========================
# 14b | training labels v2: 5 classes (G S1 S2 PINE H), old P1 ignored, self-cleaning with U-Net v1
#==========================
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw_veg"
IGNORE, CONF = 255, 80                                  # drop label where v1 disagrees with >= 80 % confidence
NAMES = ["G", "S1", "S2", "PINE", "H"]
V1_TO_V2 = np.array([0, 1, 2, IGNORE, 3, 4], "uint8")   # v1 codes G S1 S2 P1 P2 H -> v2 codes

# 1. v1 labels -> v2 codes (P1 -> ignore)
with rasterio.open(RAW / "labels_2016_0p625m.tif") as s:
    y1, prof = s.read(1), s.profile
y = np.full_like(y1, IGNORE)
ok = y1 < 6
y[ok] = V1_TO_V2[y1[ok]]

# 2. U-Net v1 prediction -> v2 codes; v1 "P1" predictions are not trusted, so they never remove a label
with rasterio.open(RAW / "unet_v1/unet_v1_2016_0p625m.tif") as s:
    p1, conf = s.read(1), s.read(2)
p = np.full_like(p1, IGNORE)
okp = p1 < 6
p[okp] = V1_TO_V2[p1[okp]]
drop = (y != IGNORE) & (p != IGNORE) & (p != y) & (conf >= CONF)

# 3. report and save
px = 0.625 * 0.625 / 1e4                                # ha per pixel
rows = []
for k, n in enumerate(NAMES):
    before = (y == k).sum() * px
    removed = (drop & (y == k)).sum() * px
    rows.append({"class": n, "label_ha": round(before), "removed_ha": round(removed),
                 "removed_%": round(removed / before * 100, 1) if before else 0,
                 "kept_ha": round(before - removed)})
print(f"old P1 labels set to ignore: {(y1 == 3).sum() * px:.0f} ha")
print(pd.DataFrame(rows).to_string(index=False))
pd.DataFrame(rows).to_csv(RAW / "labels_v2_cleaning.csv", index=False)

y[drop] = IGNORE
with rasterio.open(RAW / "labels_v2_0p625m.tif", "w", **prof) as d:
    d.write(y, 1)
print("saved:", RAW / "labels_v2_0p625m.tif")
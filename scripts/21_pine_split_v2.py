#==========================
# 21 | v2 maps -> 10 m, model class PINE split into P1 / P2 by CHM rule (+ 5x5 vote), 6-class maps
#==========================
from pathlib import Path
import numpy as np
import rasterio
from scipy.ndimage import uniform_filter
from grid import BOX

RAW = Path(__file__).resolve().parents[1] / "data/raw_veg"
MAPS = {"rf_v2": (RAW / "rf_v2_1p25m.tif", 8),                       # name: (5-class map, pixels per 10 m)
        "unet_v2": (RAW / "unet_v2/unet_v2_2016_0p625m.tif", 16),
        "unet_v2_nochm": (RAW / "unet_v2_nochm/unet_v2_nochm_2016_0p625m.tif", 16)}   # aerial-only (no-LiDAR area)
NAMES6 = ["G", "S1", "S2", "P1", "P2", "H"]

# p95 height and canopy cover (> 2 m) of every 10 m cell in the box
with rasterio.open(RAW / "chm_2015dsm_2019dem_1m.tif") as s:
    chm = np.clip(s.read(1, masked=True).filled(np.nan).astype("float32"), 0, 40)
H, W = chm.shape[0] // 10, chm.shape[1] // 10
c = chm.reshape(H, 10, W, 10).swapaxes(1, 2).reshape(H, W, 100)
p95 = np.nanpercentile(c, 95, axis=2)
cover = (c > 2).sum(axis=2) / np.maximum((~np.isnan(c)).sum(axis=2), 1)
closed = (p95 >= 10) & (cover >= 0.7)                              # rule set 11-20 (step 12)
tr10 = rasterio.Affine(10, 0, BOX[0], 0, -10, BOX[3])

for name, (path, f) in MAPS.items():
    if not path.exists():
        print("skip", name); continue
    m = rasterio.open(path).read(1)
    b = m.reshape(H, f, W, f)
    counts = np.stack([(b == k).sum(axis=(1, 3)) for k in range(5)])   # pixels of each class per 10 m cell
    cls5 = np.where(counts.sum(axis=0) > 0, counts.argmax(axis=0), 255)

    out = np.full((H, W), 255, "uint8")
    for k5, k6 in [(0, 0), (1, 1), (2, 2), (4, 5)]:                # G S1 S2 H keep their meaning
        out[cls5 == k5] = k6
    pine = cls5 == 3
    out[pine & closed], out[pine & ~closed] = 4, 3                # PINE -> P2 closed / P1 open

    v1 = uniform_filter(((out == 3) & pine).astype("float32"), 5)  # 5x5 vote between P1 and P2, inside PINE only
    v2 = uniform_filter(((out == 4) & pine).astype("float32"), 5)
    out[pine & (v1 > v2)], out[pine & (v2 > v1)] = 3, 4

    print(f"\n{name}: area at 10 m (ha)")
    print("  " + "  ".join(f"{n} {(out == k).sum() / 100:.0f}" for k, n in enumerate(NAMES6)))
    prof = dict(driver="GTiff", height=H, width=W, count=1, dtype="uint8", crs="EPSG:2193",
                transform=tr10, nodata=255, compress="deflate")
    with rasterio.open(RAW / f"{name}_10m_6class.tif", "w", **prof) as d:
        d.write(out, 1)
    print("  saved:", RAW / f"{name}_10m_6class.tif")
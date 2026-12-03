#==========================
# 11 | CHM by LCDB 2012 class (P1/P2 threshold, label-cleaning thresholds)
#==========================
from pathlib import Path
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CHM = ROOT / "data/raw_veg/chm_2015dsm_2019dem_1m.tif"
LAB = ROOT / "data/raw_veg/lcdb2012_studyarea.gpkg"
OUT = ROOT / "data/raw_veg/chm_71_hist_10m.png"

with rasterio.open(CHM) as s:
    chm = s.read(1, masked=True).filled(np.nan).astype("float32")
    tr, shape = s.transform, s.shape
lab = gpd.read_file(LAB)
cls = rasterize(zip(lab.geometry, lab.Class_2012), out_shape=shape,
                transform=tr, fill=0, dtype="int16")      # LCDB code per 1 m pixel

ok = ~np.isnan(chm) & (cls > 0)
print(f"LiDAR covers {ok.sum() / (cls > 0).sum() * 100:.1f}% of the study polygon")
print("class  ha_with_LiDAR  CHM p5/p25/p50/p75/p95 (m)")
for c in [40, 41, 51, 52, 54, 69, 71]:
    v = chm[ok & (cls == c)]
    print(f"{c:5d} {v.size / 1e4:10.1f}   {np.percentile(v, [5, 25, 50, 75, 95]).round(1)}")

# 71 at stand level: median CHM of each 10 m cell (100 pixels)
p71 = np.where(ok & (cls == 71), np.clip(chm, 0, 40), np.nan)
H, W = shape[0] // 10, shape[1] // 10
med = np.nanmedian(p71.reshape(H, 10, W, 10).swapaxes(1, 2).reshape(H, W, 100), axis=2)
m = med[~np.isnan(med)]
print(f"\n71 with LiDAR: {m.size / 100:.0f} ha (10 m cells)")
for t in [3, 5, 8, 10, 12, 15]:
    print(f"  10 m cells with median CHM < {t:2d} m: {(m < t).sum() / 100:6.1f} ha ({(m < t).mean() * 100:4.1f}%)")

plt.hist(m, bins=80, range=(0, 40))
plt.xlabel("median CHM of 10 m cell (m)"); plt.ylabel("10 m cells")
plt.title("LCDB 2012 Exotic Forest (71), 2015 LiDAR")
plt.savefig(OUT, dpi=150)
print("saved:", OUT)
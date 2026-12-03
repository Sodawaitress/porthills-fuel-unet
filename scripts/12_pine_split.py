#==========================
# 12 | LCDB 71 at 10 m: p95 height x canopy cover + Hansen loss year -> P1/P2/H
#==========================
from pathlib import Path
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
from rasterio.windows import from_bounds
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
CHM = ROOT / "data/raw_veg/chm_2015dsm_2019dem_1m.tif"
LAB = ROOT / "data/raw_veg/lcdb2012_studyarea.gpkg"
HANSEN = ("/vsicurl/https://storage.googleapis.com/earthenginepartners-hansen/"
          "GFC-2023-v1.11/Hansen_GFC-2023-v1.11_lossyear_40S_170E.tif")
OUT = ROOT / "data/raw_veg"

# 1 m CHM and LCDB 71 mask
with rasterio.open(CHM) as s:
    chm = np.clip(s.read(1, masked=True).filled(np.nan).astype("float32"), 0, 40)
    tr, shape, crs = s.transform, s.shape, s.crs
lab = gpd.read_file(LAB)
is71 = rasterize(lab[lab.Class_2012 == 71].geometry, out_shape=shape, transform=tr, fill=0, dtype="uint8")

# 10 m cells: 100 pixels each
H, W = shape[0] // 10, shape[1] // 10
blk = lambda a: a.reshape(H, 10, W, 10).swapaxes(1, 2).reshape(H, W, 100)
c = blk(chm)
p95 = np.nanpercentile(c, 95, axis=2)                       # height of the tall part
cover = (c > 2).sum(axis=2) / np.maximum((~np.isnan(c)).sum(axis=2), 1)  # share of pixels > 2 m
cell71 = (blk(is71).mean(axis=2) >= 0.5) & ((~np.isnan(c)).sum(axis=2) >= 80)

# Hansen loss year (30 m, lat/lon) -> our 10 m grid, nearest neighbour
tr10 = rasterio.Affine(10, 0, tr.c, 0, -10, tr.f)
loss = np.zeros((H, W), "uint8")
with rasterio.open(HANSEN) as h:
    win = from_bounds(172.55, -43.66, 172.67, -43.56, h.transform)
    reproject(h.read(1, window=win), loss, src_transform=h.window_transform(win), src_crs=h.crs,
              dst_transform=tr10, dst_crs=crs, resampling=Resampling.nearest)

ha = 0.01                                                    # one 10 m cell
H13 = cell71 & (loss >= 13) & (loss <= 15)
H16 = cell71 & (loss == 16)
rest = cell71 & ~H13 & ~H16
print(f"71 cells with LiDAR: {cell71.sum() * ha:.0f} ha")
print(f"  Hansen 2013-15 (H): {H13.sum() * ha:.0f} ha   Hansen 2016: {H16.sum() * ha:.0f} ha")
print(f"  no tree and no Hansen (p95 < 2 m): {(rest & (p95 < 2)).sum() * ha:.0f} ha")
print("\nclosed pine (P2) area for candidate thresholds, ha (rest of 71 = P1):")
for h_ in [8, 10, 12]:
    print(f"  p95 >= {h_:2d} m:", "  ".join(f"cover>={cv:.0%}: {(rest & (p95 >= h_) & (cover >= cv)).sum() * ha:4.0f}"
                                        for cv in [0.5, 0.6, 0.7, 0.8]))

plt.hist2d(p95[rest], cover[rest] * 100, bins=[40, 20], range=[[0, 40], [0, 100]], cmap="viridis")
plt.colorbar(label="10 m cells"); plt.xlabel("p95 height (m)"); plt.ylabel("canopy cover, % pixels > 2 m")
plt.title("LCDB 71, no Hansen loss 2013-16, 2015 LiDAR")
plt.savefig(OUT / "pine_p95_cover_2d.png", dpi=150)

prof = dict(driver="GTiff", height=H, width=W, count=3, dtype="float32", crs=crs,
            transform=tr10, nodata=np.nan, compress="deflate")
with rasterio.open(OUT / "pine_10m_p95_cover_loss.tif", "w", **prof) as d:  # for QGIS checks
    d.write(np.where(cell71, p95, np.nan), 1); d.write(np.where(cell71, cover, np.nan), 2)
    d.write(np.where(cell71, loss, np.nan).astype("float32"), 3)
print("saved figure and tif in", OUT)
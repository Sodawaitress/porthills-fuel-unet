#==========================
# 14 | training labels at 0.625 m: LCDB 2012 + CHM cleaning + pine split (13)
#==========================
from pathlib import Path
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
from grid import BOX

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw_veg"
RES, SHRINK, IGNORE = 0.625, 12, 255
CLASSES = {0: "G grass", 1: "S1 gorse+manuka", 2: "S2 native broadleaf",
           3: "P1 young/open pine", 4: "P2 closed pine", 5: "H harvest 2013-15"}

# 0.625 m grid on MasterGrid2017Square: 11488 rows x 11232 cols
W, H = round((BOX[2] - BOX[0]) / RES), round((BOX[3] - BOX[1]) / RES)
tr = rasterio.Affine(RES, 0, BOX[0], 0, -RES, BOX[3])

# LCDB polygons shrunk 12 m inward, then rasterised
lab = gpd.read_file(RAW / "lcdb2012_studyarea.gpkg")
lab["geometry"] = lab.buffer(-SHRINK)
lab = lab[~lab.is_empty]
lcdb = rasterize(zip(lab.geometry, lab.Class_2012), out_shape=(H, W), transform=tr, fill=0, dtype="int16")

# CHM 1 m -> 0.625 m, nearest neighbour
chm = np.full((H, W), np.nan, "float32")
with rasterio.open(RAW / "chm_2015dsm_2019dem_1m.tif") as s:
    reproject(s.read(1, masked=True).filled(np.nan).astype("float32"), chm,
              src_transform=s.transform, src_crs=s.crs, dst_transform=tr, dst_crs=s.crs,
              src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.nearest)
ok = ~np.isnan(chm) & (chm >= -0.5)                     # LiDAR present, no big ground change

# pine classes from 13: each 10 m cell = 16 x 16 pixels
with rasterio.open(RAW / "pine_10m_classes_smoothed.tif") as s:
    pine = np.kron(s.read(1), np.ones((16, 16), "uint8"))

# rules (thresholds from step 11)
y = np.full((H, W), IGNORE, "uint8")
y[ok & np.isin(lcdb, [40, 41]) & (chm < 0.5)] = 0
y[ok & np.isin(lcdb, [51, 56]) & (chm >= 0.5) & (chm <= 6)] = 1
y[ok & (lcdb == 52) & (chm >= 0.5) & (chm <= 15)] = 1
y[ok & np.isin(lcdb, [54, 69, 68]) & (chm >= 0.5)] = 2
in71 = ok & (lcdb == 71)
y[in71 & (pine == 2)] = 3
y[in71 & (pine == 1)] = 4
y[in71 & (pine == 4)] = 5                              # pine 3 (bare) and 5 (2016) stay ignored


# keep training labels away from reference points: 30 m square around each 10 m cell
pts = gpd.read_file(ROOT / "data/reference/checkpoints_2016.gpkg")
hole = rasterize(pts.buffer(15, cap_style="square").geometry, out_shape=(H, W),
                 transform=tr, fill=0, dtype="uint8") == 1
y[hole] = IGNORE
print(f"masked around {len(pts)} reference points: {hole.sum() * RES * RES / 1e4:.1f} ha")

# report: label area per class and share of the LCDB source area kept
px = RES * RES / 1e4                                    # ha per pixel
print("class                    label ha")
for k, n in CLASSES.items():
    print(f"{k} {n:22s} {(y == k).sum() * px:8.0f}")
print(f"ignored inside study polygon: {((y == IGNORE) & (lcdb > 0)).sum() * px:.0f} ha")

prof = dict(driver="GTiff", height=H, width=W, count=1, dtype="uint8", crs="EPSG:2193",
            transform=tr, nodata=IGNORE, compress="deflate", tiled=True)
with rasterio.open(RAW / "labels_2016_0p625m.tif", "w", **prof) as d:
    d.write(y, 1)
print("saved:", RAW / "labels_2016_0p625m.tif")
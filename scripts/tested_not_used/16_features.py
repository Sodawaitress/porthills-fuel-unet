import sys
from pathlib import Path as _P
sys.path.insert(0, str(_P(__file__).resolve().parents[1]))   # grid.py is one folder up
#==========================
# 16 | RF feature stack at 1.25 m + layer check (histograms, stats, outliers) + 1.25 m labels
#==========================
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling
from rasterio.features import rasterize
from scipy.ndimage import uniform_filter
from scipy.stats import skew, kurtosis
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from grid import BOX

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data/raw_veg"
YI = ROOT / "data/external/PortHills2016_spring.tif"   # ERST619 Landsat spring composite (see README)
BASE = ("https://nz-imagery.s3-ap-southeast-2.amazonaws.com/canterbury/"
        "canterbury_2015-2016_0.3m/rgbnir/2193/")
TILES = ["BX24_10000_0301", "BX24_10000_0302", "BX24_10000_0401", "BX24_10000_0402"]
RES = 1.25
W, H = round((BOX[2] - BOX[0]) / RES), round((BOX[3] - BOX[1]) / RES)    # 5616 x 5744
tr = rasterio.Affine(RES, 0, BOX[0], 0, -RES, BOX[3])

def warp(path, band, how):
    """Resample one band onto the 1.25 m grid."""
    out = np.full((H, W), np.nan, "float32")
    with rasterio.open(path) as s:
        reproject(s.read(band, masked=True).filled(np.nan).astype("float32"), out,
                  src_transform=s.transform, src_crs=s.crs, dst_transform=tr, dst_crs="EPSG:2193",
                  src_nodata=np.nan, dst_nodata=np.nan, resampling=how)
    return out

def local_sd(x, size):
    """Standard deviation in a size x size window (texture)."""
    m, m2 = uniform_filter(x, size), uniform_filter(x * x, size)
    return np.sqrt(np.maximum(m2 - m * m, 0))

# aerial 0.3 m -> 1.25 m average (reads only the box, over the web)
srcs = [rasterio.open(BASE + t + ".tiff") for t in TILES]
img, _ = merge(srcs, bounds=BOX, res=RES, indexes=[1, 2, 3, 4], resampling=Resampling.average)
r, g, b, nir = img.astype("float32")
bright = (r + g + b) / 3

chm = RAW / "chm_2015dsm_2019dem_1m.tif"
feats = {"R": r, "G": g, "B": b, "NIR": nir,
         "NDVI": (nir - r) / np.maximum(nir + r, 1),
         "tex3": local_sd(bright, 3), "tex7": local_sd(bright, 7),
         "chm_mean": np.clip(warp(chm, 1, Resampling.average), 0, 40),
         "chm_max": np.clip(warp(chm, 1, Resampling.max), 0, 40),
         "YI_spr": warp(YI, 8, Resampling.bilinear) if YI.exists() else np.full((H, W), np.nan, "float32")}
print("YI_spr:", "loaded" if YI.exists() else "NOT FOUND, left empty")

# layer check inside study polygon where LiDAR exists (1 M random pixels)
area = gpd.read_file(ROOT / "data/boundary/FireExtent2017_2193_500m/FireExtent2017_2193_500m.shp").to_crs(2193)
mask = (rasterize(area.geometry, out_shape=(H, W), transform=tr, fill=0, dtype="uint8") == 1) \
       & ~np.isnan(feats["chm_mean"])
idx = np.random.default_rng(0).choice(mask.sum(), 1_000_000, replace=False)
rows, (fig, axs) = [], plt.subplots(2, 5, figsize=(18, 7))
for (name, x), ax in zip(feats.items(), axs.ravel()):
    allv = x[mask]
    v = allv[idx]; v = v[~np.isnan(v)]
    q1, q3 = np.percentile(v, [25, 75])
    rows.append({"layer": name, "nan_%": np.isnan(allv).mean() * 100,
                 "min": v.min(), "p1": np.percentile(v, 1), "median": np.median(v),
                 "p99": np.percentile(v, 99), "max": v.max(), "mean": v.mean(), "sd": v.std(),
                 "skew": skew(v), "kurtosis": kurtosis(v),
                 "extreme_outliers_%": ((v < q1 - 3 * (q3 - q1)) | (v > q3 + 3 * (q3 - q1))).mean() * 100})
    ax.hist(v, bins=100); ax.set_title(name)
check = pd.DataFrame(rows).round(3)
check.to_csv(RAW / "layer_check_1p25m.csv", index=False)
fig.tight_layout(); fig.savefig(RAW / "layer_check_1p25m.png", dpi=120)
print(check.to_string(index=False))

# labels 0.625 m -> 1.25 m: keep only if all 4 pixels agree
with rasterio.open(RAW / "labels_2016_0p625m.tif") as s:
    y = s.read(1).reshape(H, 2, W, 2).swapaxes(1, 2).reshape(H, W, 4)
y125 = np.where((y == y[..., :1]).all(axis=2), y[..., 0], 255).astype("uint8")

prof = dict(driver="GTiff", height=H, width=W, crs="EPSG:2193", transform=tr,
            compress="deflate", tiled=True)
with rasterio.open(RAW / "features_1p25m.tif", "w", count=len(feats), dtype="float32", nodata=np.nan, **prof) as d:
    for i, (name, x) in enumerate(feats.items(), 1):
        d.write(x, i); d.set_band_description(i, name)
with rasterio.open(RAW / "labels_2016_1p25m.tif", "w", count=1, dtype="uint8", nodata=255, **prof) as d:
    d.write(y125, 1)
print("saved features_1p25m.tif, labels_2016_1p25m.tif, layer_check_1p25m.csv/.png")
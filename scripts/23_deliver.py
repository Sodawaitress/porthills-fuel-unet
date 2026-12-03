#==========================
# 23 | deliverables from the final model (U-Net v2): 10 m LCDB-coded fuel grid (GeoTIFF + ESRI ASCII) for
#      Prometheus, extension / height / harvest-year / source / check-and-update layers, 20 m version for the
#      group RF, accuracy tables
#==========================
# Inputs (made by earlier scripts, not in the repository): data/raw_veg/unet_v2_10m_6class.tif (script 21), unet_v2/unet_v2_2016_0p625m.tif (confidence),
#   chm_2015dsm_2019dem_1m.tif, lcdb2012_studyarea.gpkg, data/reference/accuracy/*; Hansen over the web.
# Output: deliverables/{for_Frank, for_group, layers, accuracy}
import argparse
import shutil
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
from rasterio.windows import from_bounds
from scipy.ndimage import label
from grid import BOX

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser()
ap.add_argument("--variant", choices=["splice", "aerial"], default="splice",
                help="splice: U-Net v2 with LiDAR + aerial-only where no LiDAR (main); aerial: aerial-only everywhere")
VAR = ap.parse_args().variant
RAW = ROOT / "data/raw_veg"
DEL = ROOT / "deliverables" if VAR == "splice" else ROOT / "deliverables/alternative_aerial_only"
for sub in ["for_Frank", "for_group", "layers", "accuracy"]:
    (DEL / sub).mkdir(parents=True, exist_ok=True)
HANSEN = ("/vsicurl/https://storage.googleapis.com/earthenginepartners-hansen/"
          "GFC-2023-v1.11/Hansen_GFC-2023-v1.11_lossyear_40S_170E.tif")
H, W = round((BOX[3] - BOX[1]) / 10), round((BOX[2] - BOX[0]) / 10)
tr = rasterio.Affine(10, 0, BOX[0], 0, -10, BOX[3])
ND = -9999
NAMES = ["G", "S1", "S2", "P1", "P2", "H"]
LCDB_TO_CLS = {40: 0, 41: 0, 51: 1, 52: 1, 56: 1, 54: 2, 69: 2, 68: 2, 71: 4, 64: 5}   # LCDB code -> fuel class
NONFUEL = [1, 2, 6, 20, 30, 33]

def save(path, arr, dtype, nodata, desc=None, count=1):
    prof = dict(driver="GTiff", height=arr.shape[-2], width=arr.shape[-1], count=count, dtype=dtype,
                crs="EPSG:2193", transform=tr if arr.shape[-2] == H else tr * tr.scale(2, 2),
                nodata=nodata, compress="deflate")
    with rasterio.open(path, "w", **prof) as d:
        d.write(arr if count > 1 else arr[None])
        for i, t in enumerate(desc or [], 1):
            d.set_band_description(i, t)

# ---- inputs on the 10 m grid
cls = rasterio.open(RAW / "unet_v2_10m_6class.tif").read(1)          # 0-5, 255 = no LiDAR
if VAR == "aerial":
    cls[:] = 255                                                       # no height model: aerial-only everywhere
area = gpd.read_file(ROOT / "data/boundary/FireExtent2017_2193_500m/FireExtent2017_2193_500m.shp").to_crs(2193)
inpoly = rasterize(area.geometry, out_shape=(H, W), transform=tr, fill=0, dtype="uint8") == 1
lab = gpd.read_file(RAW / "lcdb2012_studyarea.gpkg")
lcdb = rasterize(zip(lab.geometry, lab.Class_2012), out_shape=(H, W), transform=tr, fill=0, dtype="int16")
with rasterio.open(RAW / "chm_2015dsm_2019dem_1m.tif") as s:
    c = np.clip(s.read(1, masked=True).filled(np.nan).astype("float32"), 0, 40)
height = np.nanmean(c.reshape(H, 10, W, 10), axis=(1, 3))
del c
with rasterio.open(RAW / "unet_v2/unet_v2_2016_0p625m.tif") as s:
    conf = s.read(2).astype("float32").reshape(H, 16, W, 16).mean(axis=(1, 3)) / 100
loss = np.zeros((H, W), "uint8")
with rasterio.open(HANSEN) as h:
    win = from_bounds(172.55, -43.66, 172.68, -43.55, h.transform)
    reproject(h.read(1, window=win), loss, src_transform=h.window_transform(win), src_crs=h.crs,
              dst_transform=tr, dst_crs="EPSG:2193", resampling=Resampling.nearest)

# ---- final fuel class (0-5) and LCDB code
model1 = inpoly & (cls < 6) & ~np.isin(lcdb, NONFUEL)                 # U-Net v2 with LiDAR
# no-LiDAR area: aerial-only U-Net v2 (19b --no-chm), 5 classes G S1 S2 PINE H; PINE cannot be split -> code 7
NOCHM = RAW / "unet_v2_nochm/unet_v2_nochm_2016_0p625m.tif"
cls2 = np.full((H, W), 255, "uint8")
if NOCHM.exists():
    with rasterio.open(NOCHM) as s:
        b = s.read(1).reshape(H, 16, W, 16).swapaxes(1, 2).reshape(H, W, 256)
        n5 = np.stack([(b == k).sum(axis=2) for k in range(5)])
        cls2 = np.where(n5.sum(axis=0) > 0, np.array([0, 1, 2, 7, 5])[n5.argmax(axis=0)], 255).astype("uint8")
        conf2 = s.read(2).astype("float32").reshape(H, 16, W, 16).mean(axis=(1, 3)) / 100
    conf = np.where(model1, conf, conf2)
else:
    print("no aerial-only model found:", NOCHM.name, "-> no-LiDAR area filled from LCDB 2012")
model2 = inpoly & ~model1 & (cls2 < 255) & ~np.isin(lcdb, NONFUEL)
model = model1 | model2
fuel = np.full((H, W), 255, "uint8")
fuel[model1], fuel[model2] = cls[model1], cls2[model2]
harv16 = model & (loss == 16) & np.isin(fuel, [3, 4, 5, 7])            # cut after the photos, before the fire
fuel[harv16] = 5
code = np.full((H, W), ND, "int16")                                   # LCDB codes for Prometheus
base = np.array([40, 51, 54, 71, 71, 64, 0, 71])                      # index 7 = pine, P1/P2 unknown
code[model] = base[fuel[model]]
for keep, k in [(41, 0), (52, 1), (69, 2)]:                           # keep the finer LCDB code when consistent
    code[model & (lcdb == keep) & (fuel == k)] = keep
fill = inpoly & ~model & (lcdb > 0)                                   # no LiDAR or non-fuel: LCDB 2012 as is
code[fill] = lcdb[fill]
source = np.zeros((H, W), "uint8")
source[model1], source[fill], source[model2] = 1, 2, 3                # 1 model with LiDAR, 2 LCDB 2012, 3 aerial-only model
ext = np.zeros((H, W), "uint8")                                       # extension code
ext[model & (fuel == 3)] = 1                                          # young / open pine (fire carried by grass)
ext[model & (fuel == 4)] = 2                                          # closed pine
ext[model & (fuel == 5) & (loss >= 13) & (loss <= 15)] = 3            # harvested 2013-15 (slash / regrowth)
ext[harv16] = 4                                                        # harvested 2016, after the photos
hyear = np.where(inpoly & (loss >= 12) & (loss <= 16), 2000 + loss.astype("int16"), 0).astype("int16")

# check & update: LCDB 2012 fuel class vs final class; "update" only if confident (>= 0.7) and >= 0.25 ha patch
lcls = np.full((H, W), 255, "uint8")
for k, v in LCDB_TO_CLS.items():
    lcls[lcdb == k] = v
fcmp = np.where(fuel == 7, 4, fuel)                                   # unsplit pine counts as LCDB 71
differs = model & (lcls < 6) & (lcls != fcmp)
strong = differs & (conf >= 0.7)
lb, n = label(strong)
size = np.bincount(lb.ravel())[lb]
check = np.zeros((H, W), "uint8")
check[model & ~differs] = 1                                            # agrees with LCDB
check[differs] = 3                                                     # differs, uncertain
check[strong & (size >= 25)] = 2                                       # LCDB needs update
check[~inpoly] = 255

# ---- write: for Frank (Prometheus wants ESRI ASCII, same grid for all inputs)
L = DEL / "layers"
save(L / "fuel_2017_LCDBcode_10m.tif", code, "int16", ND, ["LCDB 2012 codes, updated (U-Net v2 + rules)"])
save(L / "extension_code_10m.tif", ext, "uint8", 0, ["1 young/open pine, 2 closed pine, 3 harvest 2013-15, 4 harvest 2016"])
save(L / "source_10m.tif", source, "uint8", 0, ["1 U-Net v2 with LiDAR, 2 LCDB 2012 (non-fuel or no model), 3 aerial-only U-Net v2 (no LiDAR)"])
save(L / "mean_canopy_height_10m.tif", np.where(inpoly, height, ND).astype("float32"), "float32", ND, ["mean CHM 2015 (m)"])
save(L / "harvest_year_10m.tif", hyear, "int16", 0, ["Hansen GFC v1.11 loss year 2012-2016"])
save(L / "check_update_10m.tif", check, "uint8", 255, ["1 agrees, 2 LCDB needs update, 3 differs (uncertain)"])
with rasterio.open(L / "fuel_2017_LCDBcode_10m.tif") as s, \
     rasterio.open(DEL / "for_Frank/fuel_2017_10m.asc", "w", driver="AAIGrid", height=H, width=W, count=1,
                   dtype="int16", crs="EPSG:2193", transform=tr, nodata=ND) as d:
    d.write(s.read(1), 1)
with rasterio.open(L / "extension_code_10m.tif") as s, \
     rasterio.open(DEL / "for_Frank/extension_code_10m.asc", "w", driver="AAIGrid", height=H, width=W, count=1,
                   dtype="int16", crs="EPSG:2193", transform=tr, nodata=ND) as d:
    d.write(s.read(1).astype("int16"), 1)

# ---- for the group RF: 20 m majority class + class fractions + mean height (MasterGrid2017Square lattice)
# Fuel class for every cell in the polygon: model where available, else LCDB 2012 class (same rule as the 10 m grid).
fuel_all = fuel.copy()
fuel_all[fill & (lcls < 6)] = lcls[fill & (lcls < 6)]                 # LCDB fill (no LiDAR)
fuel_all[fill & np.isin(lcdb, NONFUEL)] = 6                           # non-fuel
f4 = fuel_all.reshape(H // 2, 2, W // 2, 2).swapaxes(1, 2).reshape(H // 2, W // 2, 4)
valid = (f4 < 255).any(axis=2)                                        # 20 m cell has at least one 10 m cell in the polygon
nval = np.maximum((f4 < 255).sum(axis=2), 1)
frac = np.stack([(f4 == k).sum(axis=2) / nval for k in range(8)]).astype("float32")
frac[:, ~valid] = np.nan                                              # outside the study area = NoData
maj = np.where(valid, frac.argmax(axis=0), 255).astype("uint8")
s4 = source.reshape(H // 2, 2, W // 2, 2).max(axis=(1, 3))            # highest source code in the 2 x 2
s4[~valid] = 0
h20 = np.nanmean(height[:H // 2 * 2, :W // 2 * 2].reshape(H // 2, 2, W // 2, 2), axis=(1, 3))
save(DEL / "for_group/veg_2017_20m_majority.tif", maj, "uint8", 255, ["0 G,1 S1,2 S2,3 P1,4 P2,5 H,6 non-fuel,7 pine (no LiDAR, P1/P2 unknown)"])
save(DEL / "for_group/veg_2017_20m_fractions.tif", frac, "float32", np.nan,
     [f"share {n}" for n in NAMES + ["non-fuel", "pine no LiDAR"]], count=8)
save(DEL / "for_group/veg_2017_20m_source.tif", s4, "uint8", 0, ["1 U-Net v2 with LiDAR, 2 includes LCDB 2012, 3 includes aerial-only model"])
save(DEL / "for_group/mean_canopy_height_20m.tif", h20.astype("float32"), "float32", np.nan, ["mean CHM 2015 (m); NaN = no LiDAR"])

# ---- code table and accuracy
px = 0.01                                                              # ha per 10 m cell
rows = [{"code": k, "cells": int((code == k).sum()), "ha": round((code == k).sum() * px, 1)} for k in np.unique(code[code != ND])]
pd.DataFrame(rows).to_csv(DEL / "for_Frank/code_areas.csv", index=False)
# accuracy: only the final map and LCDB 2012 (tried-and-dropped models stay in data/reference/accuracy and the workflow)
ACC = ROOT / "data/reference/accuracy"
for f in ["overall_accuracy.csv", "ua_pa_area.csv", "paired_vs_lcdb.csv"]:
    d = pd.read_csv(ACC / f)
    d[d["map"].isin(["LCDB2012", "UNet_v2"])].replace({"map": {"UNet_v2": "final_map_UNet_v2"}}).to_csv(DEL / "accuracy" / f, index=False)
shutil.copy(ACC / "confusion_LCDB2012.csv", DEL / "accuracy/confusion_LCDB2012.csv")
shutil.copy(ACC / "confusion_UNet_v2.csv", DEL / "accuracy/confusion_final_map_UNet_v2.csv")
print("study polygon cells:", inpoly.sum(), " model with LiDAR:", model1.sum(), " aerial-only:", model2.sum(), " LCDB fill:", fill.sum())
print("check & update (ha): agrees", (check == 1).sum() * px, " needs update", (check == 2).sum() * px,
      " uncertain", (check == 3).sum() * px)
print(pd.DataFrame(rows).to_string(index=False))
print(VAR, "saved in", DEL)

#==========================
# 15 | stratified random reference points (10 m cells), blind file for interpretation
#==========================
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize
from grid import BOX

ROOT = Path(__file__).resolve().parents[1]
RAW, OUT = ROOT / "data/raw_veg", ROOT / "data/reference"
OUT.mkdir(exist_ok=True)
N = {"G": 50, "S1": 35, "S2": 35, "P1": 35, "P2": 35, "H": 35, "Other": 35}   # option A
rng = np.random.default_rng(2017)

# 10 m grid on MasterGrid2017Square
tr = rasterio.Affine(10, 0, BOX[0], 0, -10, BOX[3])
H_, W_ = round((BOX[3] - BOX[1]) / 10), round((BOX[2] - BOX[0]) / 10)

# population: study polygon cells with LiDAR (>= 80 of 100 pixels)
area = gpd.read_file(ROOT / "data/boundary/FireExtent2017_2193_500m/FireExtent2017_2193_500m.shp").to_crs(2193)
inpoly = rasterize(area.geometry, out_shape=(H_, W_), transform=tr, fill=0, dtype="uint8") == 1
with rasterio.open(RAW / "chm_2015dsm_2019dem_1m.tif") as s:
    valid = ~s.read(1, masked=True).mask
lidar = valid.reshape(H_, 10, W_, 10).sum(axis=(1, 3)) >= 80
pop = inpoly & lidar

# strata: LCDB 2012 (not shrunk) at cell centre + pine split from step 13
lab = gpd.read_file(RAW / "lcdb2012_studyarea.gpkg")
lcdb = rasterize(zip(lab.geometry, lab.Class_2012), out_shape=(H_, W_), transform=tr, fill=0, dtype="int16")
pine = rasterio.open(RAW / "pine_10m_classes_smoothed.tif").read(1)
st = np.full((H_, W_), "Other", dtype="<U5")
st[np.isin(lcdb, [40, 41])] = "G"
st[np.isin(lcdb, [51, 52, 56])] = "S1"
st[np.isin(lcdb, [54, 69, 68])] = "S2"
st[pine == 2] = "P1"; st[pine == 1] = "P2"; st[pine == 4] = "H"   # pine 3, 5 and other 71 stay "Other"

rows, keys, areas = [], [], []
for name, n in N.items():
    r, c = np.nonzero(pop & (st == name))
    areas.append({"stratum": name, "cells": r.size, "ha": r.size / 100})
    pick = rng.choice(r.size, size=min(n, r.size), replace=False)
    for i in pick:
        x, y = rasterio.transform.xy(tr, r[i], c[i])        # cell centre
        rows.append({"x": x, "y": y}); keys.append(name)

order = rng.permutation(len(rows))                            # shuffle so ids reveal nothing
pts = pd.DataFrame(rows).iloc[order].reset_index(drop=True)
pts.insert(0, "id", np.arange(1, len(pts) + 1))
for col in ["ref_class", "confidence", "notes", "burned"]:
    pts[col] = ""
gdf = gpd.GeoDataFrame(pts, geometry=gpd.points_from_xy(pts.x, pts.y), crs=2193)
gdf.to_file(OUT / "checkpoints_2016.gpkg")
pd.DataFrame({"id": pts.id, "stratum": np.array(keys)[order]}).to_csv(OUT / "checkpoints_2016_strata.csv", index=False)
pd.DataFrame(areas).to_csv(OUT / "strata_areas.csv", index=False)
print(pd.DataFrame(areas).to_string(index=False))
print(f"{len(gdf)} points saved in {OUT}  (do not open *_strata.csv until interpretation is done)")
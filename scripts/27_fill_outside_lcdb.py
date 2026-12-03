#==========================
# 27 | fill the cells outside the study polygon (NoData in the 23 output) with LCDB v6 Class_2012 codes,
#      so the Prometheus fuel grid has values over the whole MasterGrid2017Square (no artificial fire break)
#==========================
# Run after 23_deliver.py. Inputs: deliverables/layers/{fuel_2017_LCDBcode_10m, source_10m}.tif,
#   data/raw_veg/lcdb_v6_years_box.gpkg (LCDB v6.0, whole box). Class_2012 = latest pre-fire LCDB date
#   (Class_2018 is after the 2017 fire).
# Output (overwritten in place): layers/fuel_2017_LCDBcode_10m.tif, layers/source_10m.tif (new value 4 =
#   outside the study area, LCDB 2012, not assessed), for_Frank/fuel_2017_10m.asc, for_Frank/code_areas.csv
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.features import rasterize

ROOT = Path(__file__).resolve().parents[1]
DEL = ROOT / "deliverables"
ND = -9999

with rasterio.open(DEL / "layers/fuel_2017_LCDBcode_10m.tif") as src:
    fuel, prof = src.read(1), src.profile
with rasterio.open(DEL / "layers/source_10m.tif") as src:
    source, sprof = src.read(1), src.profile

lcdb = gpd.read_file(ROOT / "data/raw_veg/lcdb_v6_years_box.gpkg").to_crs(prof["crs"])
lcdb12 = rasterize(((g, int(c)) for g, c in zip(lcdb.geometry, lcdb["Class_2012"])),
                   out_shape=fuel.shape, transform=prof["transform"], fill=ND, dtype="int32")

gap = (fuel == ND) & (lcdb12 != ND)          # outside the study polygon, LCDB has a value
fuel = fuel.copy()
fuel[gap] = lcdb12[gap]
source = source.copy()
source[gap] = 4
print(f"filled {gap.sum()} cells ({gap.sum() / 100:.1f} ha); still NoData: {(fuel == ND).sum()}")

with rasterio.open(DEL / "layers/fuel_2017_LCDBcode_10m.tif", "w", **prof) as dst:
    dst.write(fuel, 1)
with rasterio.open(DEL / "layers/source_10m.tif", "w", **sprof) as dst:
    dst.write(source, 1)
    dst.update_tags(1, source="0 outside box/no data, 1 U-Net v2 with LiDAR, 2 LCDB 2012 non-fuel, "
                              "3 aerial-only U-Net v2, 4 outside study area: LCDB 2012 (not assessed)")

# ESRI ASCII for Prometheus (same header as before)
t = prof["transform"]
hdr = (f"ncols        {fuel.shape[1]}\nnrows        {fuel.shape[0]}\n"
       f"xllcorner    {t.c:.12f}\nyllcorner    {t.f + t.e * fuel.shape[0]:.12f}\n"
       f"cellsize     {t.a:.12f}\nNODATA_value {ND}\n")
with open(DEL / "for_Frank/fuel_2017_10m.asc", "w") as f:
    f.write(hdr)
    np.savetxt(f, fuel, fmt="%d")

codes, n = np.unique(fuel[fuel != ND], return_counts=True)
pd.DataFrame({"code": codes, "cells": n, "ha": (n / 100).round(1)}).to_csv(
    DEL / "for_Frank/code_areas.csv", index=False)

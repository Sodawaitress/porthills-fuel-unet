#==========================
# 10 | 2015 LiDAR DSM on MasterGrid2017Square -> CHM with Helen's 2018-19 DEM
#==========================
from pathlib import Path
import numpy as np
import rasterio
from rasterio.merge import merge
from grid import BOX                         # MasterGrid2017Square

ROOT = Path(__file__).resolve().parents[1]
BASE = ("https://nz-elevation.s3.ap-southeast-2.amazonaws.com/canterbury/"
        "christchurch-and-selwyn_2015/dsm_1m/2193/")
TILES = ["BX24_10000_0301", "BX24_10000_0302", "BX24_10000_0402"]  # no 0401 in 2015
DEM = ROOT / "data/PortHills_DEM_1m_2018_2019_MasterGrid2017Square/PortHills_DEM_1m_2018_2019_MasterGrid2017Square.tif"
OUT = ROOT / "data/raw_veg/chm_2015dsm_2019dem_1m.tif"
NODATA = -9999

srcs = [rasterio.open(BASE + t + ".tiff") for t in TILES]
dsm, tr = merge(srcs, bounds=BOX, res=1, nodata=NODATA)      # read only the box, over the web
dsm = dsm[0]

with rasterio.open(DEM) as d:
    print("same grid as DEM:", d.transform == tr, d.shape == dsm.shape)
    dem = d.read(1, masked=True)
    prof = d.profile

ok = (dsm != NODATA) & ~dem.mask
chm = np.where(ok, dsm - dem.filled(0), NODATA).astype("float32")
v = chm[ok]
print(f"2015 LiDAR covers {ok.mean() * 100:.1f}% of the box")
print("CHM percentiles 1/5/50/95/99 (m):", np.percentile(v, [1, 5, 50, 95, 99]).round(2))
print(f"below -0.5 m: {(v < -0.5).mean() * 100:.2f}%   above 40 m: {(v > 40).mean() * 100:.3f}%")

h, e = np.histogram(v[(v > -2) & (v < 2)], bins=80)        # datum check: peak should sit near 0
print("ground peak at (m):", round((e[h.argmax()] + e[h.argmax() + 1]) / 2, 2))

prof.update(dtype="float32", nodata=NODATA, compress="deflate")
with rasterio.open(OUT, "w", **prof) as dst:
    dst.write(chm, 1)
print("saved:", OUT)
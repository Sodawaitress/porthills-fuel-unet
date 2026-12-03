#==========================
# 08 | merge 4 LINZ tiles over study area (2015-16, look-only 2.5 m)
#==========================
from pathlib import Path
from grid import BOX                        # shared box = MasterGrid2017Square (scripts/grid.py)
import rasterio
from rasterio.merge import merge
from rasterio.enums import Resampling

ROOT = Path(__file__).resolve().parents[1]   # project folder
OUT = ROOT / "data/raw_veg/aerial_2016_studyarea_2p5m.tif"
BASE = ("https://nz-imagery.s3-ap-southeast-2.amazonaws.com/canterbury/"
        "canterbury_2015-2016_0.3m/rgbnir/2193/")
TILES = ["BX24_10000_0301", "BX24_10000_0302", "BX24_10000_0401", "BX24_10000_0402"]
RES = 2.5                                    # 20 / 2.5 = 8, nests in the 20 m MasterGrid

xmin, ymin, xmax, ymax = BOX
print("box:", xmin, ymin, xmax, ymax)

srcs = [rasterio.open(BASE + t + ".tiff") for t in TILES]
data, tr = merge(srcs, bounds=(xmin, ymin, xmax, ymax), res=RES,
                 indexes=[1, 2, 3, 4], resampling=Resampling.average)  # R,G,B,NIR

prof = dict(driver="GTiff", count=4, dtype="uint8", width=data.shape[2],
            height=data.shape[1], crs=srcs[0].crs, transform=tr, compress="deflate")
with rasterio.open(OUT, "w", **prof) as dst:
    dst.write(data)
for s in srcs:
    s.close()
print("saved:", OUT, data.shape)
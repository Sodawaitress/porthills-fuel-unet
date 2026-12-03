#==========================
# 18 | U-Net input at 0.625 m: R G B NIR (per-tile 2-98% stretch) + CHM (x6, uint8)
#==========================
from pathlib import Path
import numpy as np
import rasterio
from rasterio.merge import merge
from rasterio.warp import reproject, Resampling
from rasterio.windows import from_bounds
from grid import BOX

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw_veg"
BASE = ("https://nz-imagery.s3-ap-southeast-2.amazonaws.com/canterbury/"
        "canterbury_2015-2016_0.3m/rgbnir/2193/")
TILES = ["BX24_10000_0301", "BX24_10000_0302", "BX24_10000_0401", "BX24_10000_0402"]
RES = 0.625
W, H = round((BOX[2] - BOX[0]) / RES), round((BOX[3] - BOX[1]) / RES)    # 11232 x 11488
tr = rasterio.Affine(RES, 0, BOX[0], 0, -RES, BOX[3])

# aerial 0.3 m -> 0.625 m average
srcs = [rasterio.open(BASE + t + ".tiff") for t in TILES]
img, _ = merge(srcs, bounds=BOX, res=RES, indexes=[1, 2, 3, 4], resampling=Resampling.average)
out = np.zeros((5, H, W), "uint8")

# stretch each aerial tile on its own (different capture dates -> different colours)
for s in srcs:
    win = from_bounds(*s.bounds, transform=tr).intersection(
        rasterio.windows.Window(0, 0, W, H)).round_offsets().round_lengths()
    sl = (slice(win.row_off, win.row_off + win.height), slice(win.col_off, win.col_off + win.width))
    for b in range(4):
        x = img[b][sl].astype("float32")
        lo, hi = np.percentile(x[x > 0], [2, 98])
        out[b][sl] = np.clip((x - lo) / (hi - lo) * 255, 0, 255).astype("uint8")
        print(f"{s.name.split('/')[-1][:15]} band {b + 1}: stretch {lo:.0f}-{hi:.0f}")

# CHM 1 m -> 0.625 m bilinear, 0-40 m stored as metres x 6
chm = np.full((H, W), np.nan, "float32")
with rasterio.open(RAW / "chm_2015dsm_2019dem_1m.tif") as s:
    reproject(s.read(1, masked=True).filled(np.nan).astype("float32"), chm,
              src_transform=s.transform, src_crs=s.crs, dst_transform=tr, dst_crs=s.crs,
              src_nodata=np.nan, dst_nodata=np.nan, resampling=Resampling.bilinear)
out[4] = (np.nan_to_num(np.clip(chm, 0, 40), nan=0) * 6).round().astype("uint8")
print(f"CHM present on {(~np.isnan(chm)).mean() * 100:.1f}% of the box")

prof = dict(driver="GTiff", height=H, width=W, count=5, dtype="uint8", crs="EPSG:2193",
            transform=tr, compress="deflate", tiled=True, blockxsize=512, blockysize=512)
with rasterio.open(RAW / "unet_input_0p625m.tif", "w", **prof) as d:
    d.write(out)
    for i, n in enumerate(["R", "G", "B", "NIR", "CHMx6"], 1):
        d.set_band_description(i, n)
print("saved:", RAW / "unet_input_0p625m.tif")
#==========================
# 15b | image chips for each reference point + offline interpretation page (no QGIS needed)
#==========================
# Chips per point (red square = the 10 m reference cell):
#   _75.jpg  7.5 cm true colour, 40 m wide   (LINZ christchurch_2015-2016_0.075m, Jan-Feb 2016)
#   _fc.jpg  0.3 m false colour NIR-R-G, 100 m wide (canterbury_2015-2016_0.3m)
#   _tc.jpg  0.3 m true colour, 100 m wide
# Then open data/reference/interpret.html in a browser. Nothing from LCDB or any model is shown.
import json
import sys
import urllib.request
from pathlib import Path
import numpy as np
import geopandas as gpd
import rasterio
from rasterio.merge import merge
from rasterio.enums import Resampling
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data/reference"
PTS = Path(sys.argv[1]) if len(sys.argv) > 1 else REF / "checkpoints_2016.gpkg"
OUTDIR = Path(sys.argv[2]) if len(sys.argv) > 2 else REF      # e.g. data/reference/train for training points
CHIPS = OUTDIR / "chips"
CHIPS.mkdir(parents=True, exist_ok=True)
B75 = "https://nz-imagery.s3-ap-southeast-2.amazonaws.com/canterbury/christchurch_2015-2016_0.075m/rgb/2193/"
B30 = "https://nz-imagery.s3-ap-southeast-2.amazonaws.com/canterbury/canterbury_2015-2016_0.3m/rgbnir/2193/"
T30 = ["BX24_10000_0301", "BX24_10000_0302", "BX24_10000_0401", "BX24_10000_0402"]
X0, Y0, TW, TH = 1564000, 5190000, 240, 360        # BX24 sheet origin; 1:500 tiles are 240 x 360 m
PX = 400                                            # chip size in pixels

col = json.load(urllib.request.urlopen(B75 + "collection.json"))      # list of existing 7.5 cm tiles
have75 = {l["href"][2:-5] for l in col["links"] if l.get("rel") == "item"}

def tiles75(x0, y0, x1, y1):
    """1:500 tile names touching a box (only tiles that exist)."""
    out = []
    for r in range(int((Y0 - y1) // TH) + 1, int((Y0 - y0) // TH) + 2):
        for c in range(int((x0 - X0) // TW) + 1, int((x1 - X0) // TW) + 2):
            n = f"BX24_500_{r:03d}{c:03d}"
            if n in have75:
                out.append(n)
    return out

def read(srcs, bounds, idx):
    """Mosaic only the open datasets that touch the box, resampled to PX x PX."""
    use = [s for s in srcs if not (s.bounds.right <= bounds[0] or s.bounds.left >= bounds[2]
                                   or s.bounds.top <= bounds[1] or s.bounds.bottom >= bounds[3])]
    arr, _ = merge(use, bounds=bounds, res=(bounds[2] - bounds[0]) / PX, indexes=idx,
                   resampling=Resampling.bilinear)
    return arr

src30 = [rasterio.open(B30 + t + ".tiff") for t in T30]   # kept open for all points

def save(arr, path, half, stretch=False):
    rgb = np.moveaxis(arr[:3], 0, -1).astype("float32")
    if stretch:                                      # 2-98 % stretch for false colour
        lo, hi = np.percentile(rgb[rgb > 0], [2, 98]) if (rgb > 0).any() else (0, 255)
        rgb = (rgb - lo) / max(hi - lo, 1) * 255
    img = Image.fromarray(np.clip(rgb, 0, 255).astype("uint8"))
    d = ImageDraw.Draw(img)
    c, s = PX / 2, PX * 5 / (2 * half)               # 10 m square: 5 m either side of centre
    d.rectangle([c - s, c - s, c + s, c + s], outline=(255, 0, 0), width=2)
    img.save(path, quality=85)

pts = gpd.read_file(PTS).sort_values("id")
items = []
for _, p in pts.iterrows():
    x, y, i = p.geometry.x, p.geometry.y, int(p.id)
    b40, b100 = (x - 20, y - 20, x + 20, y + 20), (x - 50, y - 50, x + 50, y + 50)
    t75 = tiles75(*b40)
    if t75:
        s75 = [rasterio.open(B75 + t + ".tiff") for t in t75]
        save(read(s75, b40, [1, 2, 3]), CHIPS / f"{i}_75.jpg", 20)
        for s in s75:
            s.close()
    a30 = read(src30, b100, [4, 1, 2, 3])                                    # NIR, R, G, B
    save(a30[:3], CHIPS / f"{i}_fc.jpg", 50, stretch=True)
    save(a30[[1, 2, 3]], CHIPS / f"{i}_tc.jpg", 50)
    items.append({"id": i, "has75": bool(t75)})
    print(f"\r{len(items)}/{len(pts)} chips", end="", flush=True)
print()

html = (Path(__file__).with_name("15b_interpret_template.html").read_text()
        .replace("__POINTS__", json.dumps(items)))
(OUTDIR / "interpret.html").write_text(html)
print(f"{sum(it['has75'] for it in items)}/{len(items)} points have 7.5 cm imagery")
print("open:", OUTDIR / "interpret.html")

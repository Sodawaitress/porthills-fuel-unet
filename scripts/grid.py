#==========================
# grid | one place for the working grid (= Helen's MasterGrid2017Square)
#==========================
# Every script imports from here: from grid import BOX, CRS, check_nested
# Rule: grid fixed, extent clipped at the end.
#   - BOX = MasterGrid2017Square (11-20, from Helen's DEM_source_and_coverage.json):
#     edges on multiples of 20 m -> nests in MasterGrid20m and 10 / 2.5 / 1.25 / 1 / 0.625 m grids.
#   - Contains both fires + 500 m (2024 lies inside 2017).
#   - Not on the KT4 Landsat 30 m lattice (1565080 / 30 is not whole): compare with KT4 at
#     reference points / by nearest-neighbour, never mix grids in one raster stack.
#   - If the study area changes again: re-clip outputs, never resample.
from pathlib import Path
import math

ROOT = Path(__file__).resolve().parents[1]   # project folder
CRS = 2193                                   # NZGD2000 / NZTM2000
SNAP = 20                                    # team MasterGrid lattice (m)
AREA = ROOT / "data/boundary/FireExtent2017_2193_500m/FireExtent2017_2193_500m.shp"
MASTER20 = ROOT / "data/MasterGrid20m.tif"   # team grid (current version)

# MasterGrid2017Square (fixed numbers, so no file is needed to rebuild it)
BOX = (1565080, 5167640, 1572100, 5174820)   # xmin, ymin, xmax, ymax -> 7020 x 7180 m


def snap_box(xmin, ymin, xmax, ymax, step=SNAP):
    """Snap a box outward to multiples of step (m)."""
    return (math.floor(xmin / step) * step, math.floor(ymin / step) * step,
            math.ceil(xmax / step) * step, math.ceil(ymax / step) * step)


def check_nested(path, res=None):
    """Print whether a raster sits on our lattice and inside BOX (so it can be clipped, not resampled)."""
    import rasterio
    with rasterio.open(path) as src:
        r = res or src.res[0]
        b = src.bounds
        on_lattice = all(abs(v / r - round(v / r)) < 1e-6 for v in (b.left, b.top, BOX[0], BOX[3]))
        inside = b.left >= BOX[0] and b.bottom >= BOX[1] and b.right <= BOX[2] and b.top <= BOX[3]
        print(f"{Path(path).name}: {src.res[0]} m, EPSG {src.crs.to_epsg()}, "
              f"on lattice {on_lattice}, inside BOX {inside}")
        return on_lattice and inside


if __name__ == "__main__":
    print("BOX:", BOX, "size:", BOX[2] - BOX[0], "x", BOX[3] - BOX[1], "m")
    import geopandas as gpd
    a = gpd.read_file(AREA).to_crs(CRS).total_bounds
    print("study polygon inside BOX:", a[0] >= BOX[0] and a[1] >= BOX[1] and a[2] <= BOX[2] and a[3] <= BOX[3])
    check_nested(MASTER20)

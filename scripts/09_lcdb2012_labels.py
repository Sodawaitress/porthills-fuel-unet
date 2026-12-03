#==========================
# 09 | LCDB 2012 classes in the study-area polygon (labels for 2016 aerial)
#==========================
from pathlib import Path
import geopandas as gpd
from grid import BOX                        # shared box = MasterGrid2017Square (scripts/grid.py)

ROOT = Path(__file__).resolve().parents[1]   # project folder
LCDB = ROOT / "data/raw_veg/lris-lcdb-v60-land-cover-database-version-60-mainland-new-zealand-SHP/lcdb-v60-land-cover-database-version-60-mainland-new-zealand.shp"
OUT = ROOT / "data/raw_veg/lcdb2012_studyarea.gpkg"

print("box:", BOX)
area = gpd.read_file(ROOT / "data/boundary/FireExtent2017_2193_500m/FireExtent2017_2193_500m.shp").to_crs(2193)
lcdb = gpd.read_file(LCDB, mask=area)                          # polygons touching area
lab = gpd.clip(lcdb[["Class_2012", "Name_2012", "geometry"]], area)
lab = lab.assign(ha=lab.area / 10000)

print(len(lab), "polygons")
print(lab.groupby(["Class_2012", "Name_2012"])["ha"].sum()
         .sort_values(ascending=False).round(1).to_string())   # code, name, ha
lab.to_file(OUT)
print("saved:", OUT)

#==========================
# 15c | write the interpretation CSV (exported from interpret.html) back into checkpoints_2016.gpkg
#==========================
import sys
from pathlib import Path
import pandas as pd
import geopandas as gpd

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data/reference"
CSV = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/reference/interpretation_2016.csv"

GPKG = Path(sys.argv[2]) if len(sys.argv) > 2 else REF / "checkpoints_2016.gpkg"   # or train_points_2016.gpkg
pts = gpd.read_file(GPKG)
csv = pd.read_csv(CSV, dtype=str, keep_default_na=False).astype({"id": int})
pts = pts.drop(columns=["ref_class", "confidence", "notes"]).merge(csv, on="id", how="left").fillna("")
pts.to_file(GPKG)
done = pts.ref_class != ""
print(f"{done.sum()} / {len(pts)} points interpreted")
print(pts[done].ref_class.value_counts().to_string())
print(pts[done].confidence.value_counts().to_string())

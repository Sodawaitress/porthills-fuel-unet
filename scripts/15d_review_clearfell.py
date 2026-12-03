#==========================
# 15d | rule-based review of reference points after interpretation (keeps the original in ref_class_raw)
#==========================
# Rule (Yu, 11-21): H = recently harvested ground with slash still present (logs, branches, skid tracks),
# whatever the grass/regrowth cover. Same definition as the training labels (Hansen loss 2013-15).
# Points were picked from notes ("old clearfell", "logs", "skid") and strata AFTER interpretation,
# so the review knew the stratum; it only asked "is there harvest evidence?", not about any model.
from pathlib import Path
import pandas as pd
import geopandas as gpd

ROOT = Path(__file__).resolve().parents[1]
REF = ROOT / "data/reference"
CHANGES = {  # id: (new class, reason)
    74: ("H", "old clearfell, logs"), 142: ("H", "regrowth over slash"), 156: ("H", "old clearfell, logs"),
    167: ("H", "skid track + slash"), 177: ("H", "grass between skid tracks, logs"),
    211: ("H", "old clearfell, logs"), 240: ("H", "logs around"), 250: ("H", "old clearfell, logs"),
    30: ("H", "skid track + slash, seedlings"),
}
KEPT = {23: "no harvest evidence"}   # reviewed, unchanged

pts = gpd.read_file(REF / "checkpoints_2016.gpkg")
if "ref_class_raw" not in pts:
    pts["ref_class_raw"] = pts["ref_class"]
pts["ref_class"] = pts["ref_class_raw"]
for i, (c, _) in CHANGES.items():
    pts.loc[pts.id == i, "ref_class"] = c
pts.to_file(REF / "checkpoints_2016.gpkg")

log = pd.DataFrame([{"id": i, "raw": pts.loc[pts.id == i, "ref_class_raw"].item(), "final": c, "reason": r}
                    for i, (c, r) in CHANGES.items()] +
                   [{"id": i, "raw": "G", "final": "G", "reason": r} for i, r in KEPT.items()])
log.to_csv(REF / "review_clearfell_log.csv", index=False)
print(log.to_string(index=False))
print("\nfinal ref_class counts:\n", pts.ref_class.value_counts().to_string())

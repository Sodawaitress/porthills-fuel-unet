#==========================
# 20 | accuracy and area on the blind reference points (stratified estimators, Olofsson et al. 2014)
#==========================
# Maps compared on the same 260 points: LCDB 2012, KT4 Landsat RF, RF baseline, U-Net v1, U-Net no-CHM.
# Reference unit = 10 m cell; map value = majority of the map pixels in that cell.
# Population = study polygon cells with 2015 LiDAR (same as the sampling frame in script 15).
# Strata = the 7 sampling strata (script 15), weights = stratum areas -> estimators are valid for any map
# (Stehman 2014). 95 % CIs by stratified bootstrap (2000 resamples).
# Non-fuel overlay for all maps except LCDB itself: LCDB 1, 2, 6, 20, 30, 33 -> O (delivery rule).
from pathlib import Path
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.windows import from_bounds
from rasterio.features import rasterize
from rasterio.warp import reproject, Resampling
from grid import BOX

ROOT = Path(__file__).resolve().parents[1]
RAW, REF = ROOT / "data/raw_veg", ROOT / "data/reference"
OUT = REF / "accuracy"
OUT.mkdir(exist_ok=True)
CLS = ["G", "S1", "S2", "P1", "P2", "H", "O"]
MERGE_HP1 = {"G": "G", "S1": "S1", "S2": "S2", "P1": "HP1", "P2": "P2", "H": "HP1", "O": "O"}
BROAD = {"G": "grass", "P1": "grass", "S1": "scrub", "S2": "scrub", "P2": "forest", "H": "forest", "O": "other"}
O_CODES = {1, 2, 6, 20, 30, 33}
LCDB2CLS = {40: "G", 41: "G", 51: "S1", 52: "S1", 56: "S1", 54: "S2", 69: "S2", 68: "S2", 71: "P2", 64: "H"}
MODEL = dict(enumerate(["G", "S1", "S2", "P1", "P2", "H"]))
KT4 = {1: "G", 2: "S1", 3: "S2", 4: "P2", 5: "H"}
MAPS = {  # name: (path, code -> class); LCDB handled separately
    "KT4_LandsatRF": (ROOT / "Landsate8_2017_vegetation_type/fuel_class_SSp_masked.tif", KT4),
    "RF_v1": (RAW / "rf_2016_1p25m.tif", MODEL),
    "UNet_v1": (RAW / "unet_v1/unet_v1_2016_0p625m.tif", MODEL),
    "UNet_noCHM": (RAW / "unet_nochm/unet_nochm_2016_0p625m.tif", MODEL),
    "RF_v2": (RAW / "rf_v2_10m_6class.tif", MODEL),          # v2: 5 classes + CHM split of PINE (script 21)
    "UNet_v2": (RAW / "unet_v2_10m_6class.tif", MODEL),
    "UNet_v3": (RAW / "unet_v3_10m_6class.tif", MODEL),
    "UNet_v2_noCHM": (RAW / "unet_v2_nochm_10m_6class.tif", MODEL),  # aerial-only: expected accuracy for the no-LiDAR area (use H+P1 / broad; fuel split still uses CHM here)
    "Stacked_v4": (RAW / "stacked_10m_class.tif", {**MODEL, 6: "O"}),   # 26: our own model; run 20 only after choosing     # ResNet-50 encoder (19c); run 20 only after choosing on KT4
}
rng = np.random.default_rng(2017)

# ---- reference points, strata, weights
pts = gpd.read_file(REF / "checkpoints_2016.gpkg").merge(pd.read_csv(REF / "checkpoints_2016_strata.csv"), on="id")
sa = pd.read_csv(REF / "strata_areas.csv").set_index("stratum")
A = sa.ha.sum()
W = (sa.ha / A).to_dict()
lab = gpd.read_file(RAW / "lcdb2012_studyarea.gpkg")
pts = gpd.sjoin(pts, lab[["Class_2012", "geometry"]], how="left", predicate="within").drop(columns="index_right")
pts["Class_2012"] = pts.Class_2012.fillna(0).astype(int)
fire = gpd.read_file(ROOT / "data/boundary/fire2017_Port_Hills_2017_Fire_Boundary.shp").to_crs(2193)
pts["in_fire"] = pts.within(fire.union_all())
print("points inside 2017 fire:", pts.in_fire.sum())
print(f"{len(pts)} points, population {A:.0f} ha")

# ---- map value at each point: majority of pixels in the 10 m cell
def cell_value(path, lut):
    out = []
    with rasterio.open(path) as s:
        nd = s.nodata
        for g in pts.geometry:
            x, y = g.x, g.y
            if s.res[0] > 10:                                   # coarse map (KT4 30 m): pixel at the point
                v = next(s.sample([(x, y)]))[0]
                out.append(lut.get(int(v)) if v != nd else None)
                continue
            a = s.read(1, window=from_bounds(x - 5, y - 5, x + 5, y + 5, s.transform)).ravel()
            a = a[a != nd] if nd is not None else a
            out.append(lut.get(int(np.bincount(a).argmax())) if a.size else None)
    return out

pred = {"LCDB2012": [LCDB2CLS.get(c, "O") for c in pts.Class_2012]}
for name, (path, lut) in MAPS.items():
    if not path.exists():
        print(f"skip {name}: {path.name} not found"); continue
    v = cell_value(path, lut)
    pred[name] = ["O" if c in O_CODES else p for p, c in zip(v, pts.Class_2012)]

# ---- stratified estimators
def estimate(m, r, st, classes, d):
    """OA, UA/PA per class for map m vs reference r, strata st, restricted to domain d (bool).
    Domain (ratio) estimators: sum_h W_h mean(y * d) / sum_h W_h mean(d)."""
    res, dom = {"OA": 0.0}, 0.0
    num, um, ur = {k: 0.0 for k in classes}, {k: 0.0 for k in classes}, {k: 0.0 for k in classes}
    for h, w in W.items():
        i = st == h
        if not i.any():
            continue
        di = d[i]
        dom += w * np.mean(di)
        res["OA"] += w * np.mean((m[i] == r[i]) & di)
        for k in classes:
            num[k] += w * np.mean((m[i] == k) & (r[i] == k) & di)
            um[k] += w * np.mean((m[i] == k) & di)
            ur[k] += w * np.mean((r[i] == k) & di)
    res["OA"] = res["OA"] / dom if dom else np.nan
    for k in classes:
        res[f"mapped_{k}"] = um[k] / dom if dom else np.nan     # map proportion of class k in the domain
        res[f"ref_{k}"] = ur[k] / dom if dom else np.nan        # estimated true proportion of class k
        res[f"UA_{k}"] = num[k] / um[k] if um[k] else np.nan
        res[f"PA_{k}"] = num[k] / ur[k] if ur[k] else np.nan
    return res

def with_ci(m, r, st, classes, d, nboot=2000):
    est = estimate(m, r, st, classes, d)
    groups = {h: np.flatnonzero(st == h) for h in W}
    boots = []
    for _ in range(nboot):
        idx = np.concatenate([rng.choice(g, size=g.size, replace=True) for g in groups.values() if g.size])
        boots.append(estimate(m[idx], r[idx], st[idx], classes, d[idx]))
    b = pd.DataFrame(boots)
    return pd.DataFrame({"est": est, "lo": b.quantile(0.025), "hi": b.quantile(0.975)})

rows, ua_pa = [], []
DOMAINS = {"all": lambda q: q.ref_class != "",
           "high_conf": lambda q: (q.ref_class != "") & (q.confidence == "H"),
           "in_fire": lambda q: (q.ref_class != "") & q.in_fire,
           "out_fire": lambda q: (q.ref_class != "") & ~q.in_fire}
PINE1 = {"G": "G", "S1": "S1", "S2": "S2", "P1": "PINE", "P2": "PINE", "H": "H", "O": "O"}   # no P1/P2 split (aerial-only product)
SCHEMES = {"fuel": None, "H+P1": MERGE_HP1, "pine_merged": PINE1, "broad": BROAD}
st_all = pts.stratum.to_numpy()
for dname, dfun in DOMAINS.items():
    d_all = dfun(pts).to_numpy()
    for scheme, lut in SCHEMES.items():
        r = pts.ref_class.to_numpy()
        r = np.array([lut[x] if lut else x for x in r])
        classes = sorted(set(lut.values())) if lut else CLS
        for name, p in pred.items():
            m = np.array([(lut[x] if lut else x) if x is not None else None for x in p], dtype=object)
            ok = np.array([x is not None for x in m])          # points the map covers (KT4 is smaller)
            t = with_ci(m[ok], r[ok], st_all[ok], classes, d_all[ok], nboot=2000 if dname == "all" else 500)
            rows.append({"map": name, "domain": dname, "classes": scheme, "n": int((ok & d_all).sum()),
                         "OA": t.loc["OA", "est"], "OA_lo": t.loc["OA", "lo"], "OA_hi": t.loc["OA", "hi"]})
            if dname == "all":
                ua_pa.append(t.assign(map=name, classes=scheme))
                if scheme == "fuel":
                    pd.crosstab(pd.Series(m[ok], name="map"), pd.Series(r[ok], name="reference")).to_csv(OUT / f"confusion_{name}.csv")

oa = pd.DataFrame(rows)
oa.to_csv(OUT / "overall_accuracy.csv", index=False)
up = pd.concat(ua_pa).reset_index(names="metric")
up.to_csv(OUT / "ua_pa_area.csv", index=False)

fmt = lambda x: f"{x.OA:.2f} ({x.OA_lo:.2f}-{x.OA_hi:.2f}) n={x.n}"
for scheme in SCHEMES:
    print(f"\n== overall accuracy, {scheme} classes (95 % CI) ==")
    t = oa[oa.classes == scheme].assign(OA=lambda q: q.apply(fmt, axis=1))
    print(t.pivot_table(index="map", columns="domain", values="OA", aggfunc="first")[list(DOMAINS)].to_string())
f = up[up.classes == "fuel"]
print("\n== UA / PA, fuel classes, all points ==")
print(f[f.metric.str.match(r"^(UA|PA)_")].pivot_table(index="metric", columns="map", values="est").round(2).to_string())
print(f"\n== area (ha) in the population ({A:.0f} ha): estimated true area vs area each map shows ==")
ar = f[f.metric.str.match(r"^(ref|mapped)_")].pivot_table(index="metric", columns="map", values="est") * A
true = ar.loc[[f"ref_{k}" for k in CLS], "LCDB2012"].rename(lambda x: x[4:])   # LCDB covers every point
mapped = ar.loc[[f"mapped_{k}" for k in CLS]].rename(index=lambda x: x[7:])
print(mapped.assign(TRUE_estimate=true).round(0).to_string())
# ---- paired comparison against LCDB 2012 on the same points (stratified bootstrap of the OA difference)
# Overlapping CIs is a conservative test; maps evaluated on the same sample should be compared pairwise.
print("\n== paired difference in OA vs LCDB 2012 (map - LCDB), 95 % CI; significant if CI excludes 0 ==")
groups = {h: np.flatnonzero(st_all == h) for h in W}
prows = []
for dname in ["all", "in_fire"]:
    d_all = DOMAINS[dname](pts).to_numpy()
    for scheme, lut in SCHEMES.items():
        conv = lambda p: np.array([(lut[x] if lut else x) if x is not None else None for x in p], dtype=object)
        r = conv(pts.ref_class.to_numpy())
        base = conv(pred["LCDB2012"])
        for name, p in pred.items():
            if name == "LCDB2012":
                continue
            m = conv(p)
            ok = np.array([x is not None for x in m])          # KT4 covers fewer points: compare on its points
            cls_ = sorted(set(lut.values())) if lut else CLS
            oa = lambda idx: (estimate(m[idx], r[idx], st_all[idx], cls_, d_all[idx])["OA"]
                              - estimate(base[idx], r[idx], st_all[idx], cls_, d_all[idx])["OA"])
            okg = {h: g[ok[g]] for h, g in groups.items()}
            est = oa(np.flatnonzero(ok))
            bs = [oa(np.concatenate([rng.choice(g, size=g.size, replace=True) for g in okg.values() if g.size]))
                  for _ in range(2000 if dname == "all" else 1000)]
            lo, hi = np.nanpercentile(bs, [2.5, 97.5])
            prows.append({"map": name, "domain": dname, "classes": scheme, "diff": est, "lo": lo, "hi": hi,
                          "p_le_0": np.mean(np.array(bs) <= 0), "significant": lo > 0 or hi < 0})
pr = pd.DataFrame(prows)
pr.to_csv(OUT / "paired_vs_lcdb.csv", index=False)
pr["txt"] = pr.apply(lambda x: f"{x['diff']:+.3f} ({x.lo:+.3f} to {x.hi:+.3f}){' *' if x.significant else ''}", axis=1)
print(pr.pivot_table(index="map", columns=["domain", "classes"], values="txt", aggfunc="first").to_string())
print("* = 95 % CI of the difference excludes 0")
print("\nsaved:", OUT)

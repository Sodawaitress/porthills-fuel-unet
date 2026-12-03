#==========================
# 16b | labels v2 0.625 m -> 1.25 m (keep only if all 4 pixels agree), for RF
#==========================
from pathlib import Path
import numpy as np
import rasterio

RAW = Path(__file__).resolve().parents[2] / "data/raw_veg"
with rasterio.open(RAW / "labels_v2_0p625m.tif") as s:
    y, prof = s.read(1), s.profile
H, W = y.shape[0] // 2, y.shape[1] // 2
b = y.reshape(H, 2, W, 2).swapaxes(1, 2).reshape(H, W, 4)
y125 = np.where((b == b[..., :1]).all(axis=2), b[..., 0], 255).astype("uint8")
prof.update(height=H, width=W, transform=prof["transform"] * prof["transform"].scale(2, 2))
with rasterio.open(RAW / "labels_v2_1p25m.tif", "w", **prof) as d:
    d.write(y125, 1)
print("pixels per class:", {k: int((y125 == k).sum()) for k in range(5)})
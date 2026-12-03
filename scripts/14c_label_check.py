#==========================
# 14c | visual check of labels v2: 5 random 80 m windows per class, aerial vs aerial + label
#==========================
from pathlib import Path
import numpy as np
import rasterio
from rasterio.windows import Window
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw_veg"
NAMES = ["G", "S1", "S2", "PINE", "H"]
COLS = np.array([[255, 230, 80], [230, 120, 0], [0, 170, 70], [20, 70, 30], [150, 90, 40]])  # one colour per class
N, HALF = 5, 64                                          # 5 windows per class, 128 px = 80 m
rng = np.random.default_rng(1)

y = rasterio.open(RAW / "labels_v2_0p625m.tif").read(1)
img = rasterio.open(RAW / "unet_input_0p625m.tif")
fig, axs = plt.subplots(len(NAMES), 2 * N, figsize=(2 * N * 1.6, len(NAMES) * 1.8))
for k, name in enumerate(NAMES):
    r, c = np.nonzero(y[::8, ::8] == k)                  # thin out to save memory, then pick 5 at random
    pick = rng.choice(r.size, N, replace=False)
    for j, i in enumerate(pick):
        r0, c0 = r[i] * 8 - HALF, c[i] * 8 - HALF
        rgb = np.moveaxis(img.read([1, 2, 3], window=Window(c0, r0, 2 * HALF, 2 * HALF)), 0, -1)
        lab = y[r0:r0 + 2 * HALF, c0:c0 + 2 * HALF]
        over = rgb.copy().astype(float)
        m = lab < 5
        over[m] = 0.5 * over[m] + 0.5 * COLS[lab[m]]     # label colour on top, 50 % transparent
        axs[k, 2 * j].imshow(rgb); axs[k, 2 * j + 1].imshow(over.astype("uint8"))
        axs[k, 2 * j].set_title(f"{name} #{j + 1}", fontsize=7)
for a in axs.ravel():
    a.axis("off")
fig.suptitle("labels v2: aerial | aerial + label  (yellow G, orange S1, green S2, dark green PINE, brown H; no colour = ignored)", fontsize=9)
fig.tight_layout()
fig.savefig(RAW / "labels_v2_check.png", dpi=150)
print("saved:", RAW / "labels_v2_check.png")
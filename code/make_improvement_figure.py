"""Figure of the Improvement slide: the night photo at Blur 100, two crops, PhotoLab against our two weight formulas.

    python code/make_improvement_figure.py      -> slides/figures/imp_night_weights.jpg
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from miniature import LINES, miniature, weight, weight_previous
from read_test_exports import read

ROOT = Path(__file__).resolve().parents[1]
CROPS = {"top": (slice(150, 750), slice(1350, 2450)), "bottom": (slice(2350, 2950), slice(2500, 3600))}   # rows, columns


if __name__ == "__main__":
    original = read(ROOT / "nuit.jpg") / 255
    images = {
        "PhotoLab": read(ROOT / "exports" / "nuitN02_flou100.jpg"),
        "Straight line": np.round(miniature(original, 100, 100, *LINES, weight=weight) * 255).astype(np.uint8),
        "Reciprocal": np.round(miniature(original, 100, 100, *LINES, weight=weight_previous) * 255).astype(np.uint8),
    }
    fig, axes = plt.subplots(2, 3, figsize=(9, 3.9))
    for row, (zone, (rows, cols)) in enumerate(CROPS.items()):
        for col, (title, image) in enumerate(images.items()):
            ax = axes[row, col]
            ax.imshow(image[rows, cols])
            ax.set_xticks([]), ax.set_yticks([])
            if row == 0:
                ax.set_title(title, fontsize=13)
        axes[row, 0].set_ylabel(zone, fontsize=12)
    fig.tight_layout(pad=0.3)
    out = ROOT / "slides" / "figures" / "imp_night_weights.jpg"
    fig.savefig(out, dpi=200, pil_kwargs={"quality": 88})
    print(f"wrote {out.relative_to(ROOT)}")

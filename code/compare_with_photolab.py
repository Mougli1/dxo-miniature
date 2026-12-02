"""Compare the results of our program (folder our_exports/, written by miniature.py) with PhotoLab's exports,
and print what the notes quote.

    python code/compare_with_photolab.py

Test images   Three measurements of read_test_exports.py, on PhotoLab's export and on ours.
Night photo   The mean gap between two images: the difference between their values (from 0 to 255),
              without its sign, averaged over all the pixels of a zone and the three colours.
"""
from pathlib import Path

import numpy as np

from make_test_images import DISC_X, DISC_Y
from miniature import LINES
from read_test_exports import read, spot_width

ROOT = Path(__file__).resolve().parents[1]
TEST_EXPORTS = ROOT / "test_exports"
EXPORTS = ROOT / "exports"
OURS = ROOT / "our_exports"
NIGHT = {50: "nuitN01_flou50", 100: "nuitN02_flou100"}       # PhotoLab's exports of the night photo, by Blur slider


def gap(a, b):
    """Mean gap between two images, in levels from 0 to 255."""
    return np.abs(a.astype(int) - b.astype(int)).mean()


if __name__ == "__main__":
    print("Test images: PhotoLab, then our program")
    for who, folder, ext in [("PhotoLab", TEST_EXPORTS, "tif"), ("ours", OURS, "png")]:
        print(f"  {who:9} value of the blurred checkerboard (rows 0 to 299):", int(np.median(read(folder / f"checkerboard_100.{ext}")[:300])))
    for who, folder, ext in [("PhotoLab", TEST_EXPORTS, "tif"), ("ours", OURS, "png")]:
        column = read(folder / f"column_100.{ext}")
        print(f"  {who:9} width of the 15 spots of the column:", *[f"{spot_width(column, cy):3d}" for cy in DISC_Y])
    for who, folder, ext in [("PhotoLab", TEST_EXPORTS, "tif"), ("ours", OURS, "png")]:
        discs = [read(folder / f"disc_{slider:03d}.{ext}") for slider in (25, 50, 75, 100)]
        print(f"  {who:9} disc at Blur 25, 50, 75, 100: width", *[f"{spot_width(d, DISC_Y[0]):3d}" for d in discs],
              " value at the centre", *[f"{d[DISC_Y[0], DISC_X, 1]:3d}" for d in discs])

    original = read(ROOT / "nuit.jpg")
    zones = {"top, blurred": slice(0, LINES[1]), "sharp band": slice(LINES[1], LINES[2]), "bottom, blurred": slice(LINES[2], None)}
    for slider, name in NIGHT.items():
        photolab, ours = read(EXPORTS / f"{name}.jpg").astype(int), read(OURS / f"{name}.png").astype(int)
        print(f"Night photo, Blur {slider}: mean gap between PhotoLab's export and the original photo,")
        print("  mean gap between our result and PhotoLab's export, then our result minus PhotoLab's on average")
        for label, zone in zones.items():
            difference = ours[zone] - photolab[zone]
            print(f"  {label:16} {gap(photolab[zone], original[zone]):5.1f}   {gap(ours[zone], photolab[zone]):5.1f}   {difference.mean():+5.1f}")

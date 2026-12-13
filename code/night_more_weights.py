"""Night photo: more ways to weight the pixels, against PhotoLab's exports (same measure as compare_with_photolab.py).

    python code/night_more_weights.py            all the variants, Blur 50 and 100 -> intensity_results/night_photo_more.csv
    python code/night_more_weights.py quick      one variant at Blur 100, to time a run

Two questions, the two limits of the conclusion:
  1. Colours: miniature.py weights red, green and blue separately. Here, one weight per pixel, shared by its three
     colours, from the brightness of the pixel (luminance, or its brightest colour).
  2. The weights between black and white: here, the weights measured on the black and gray checkerboards
     (intensity_results/weights.csv), joined by straight lines, instead of a formula chosen by hand.
The night photo was not used to set any of these weights: it stays a validation photo.
"""
import csv
import sys
import time
from pathlib import Path

import numpy as np

from miniature import LINES, miniature, weight, weight_previous
from read_test_exports import read

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "intensity_results"
NIGHT = {50: "nuitN01_flou50", 100: "nuitN02_flou100"}
ZONES = {"top, blurred": slice(0, LINES[1]), "sharp band": slice(LINES[1], LINES[2]), "bottom, blurred": slice(LINES[2], None)}


def measured_weights():
    """Straight lines between the weights measured on the black and gray checkerboards (weight of black = 1)."""
    points = {0.0: 1.0}
    with open(RESULTS / "weights.csv") as f:
        for row in csv.DictReader(f):
            if row["group"] == "black and gray":
                points[float(row["gray"]) / 255] = float(row["weight"])
    ts, ws = np.array(sorted(points.items())).T
    return lambda v: np.interp(v, ts, ws)


def luminance(image):
    return image @ np.array([0.2126, 0.7152, 0.0722])


def brightest(image):
    return image.max(axis=2)


def shared(w, brightness):
    """One weight per pixel, from its brightness, used for its three colours."""
    return lambda image: np.repeat(w(brightness(image))[..., None], 3, axis=2)


VARIANTS = {
    "straight line, per colour": weight,
    "reciprocal, per colour": weight_previous,
    "reciprocal, shared (luminance)": shared(weight_previous, luminance),
    "reciprocal, shared (brightest colour)": shared(weight_previous, brightest),
    "measured, per colour": measured_weights(),
    "measured, shared (luminance)": shared(measured_weights(), luminance),
}


def run(names, sliders):
    original = read(ROOT / "nuit.jpg") / 255
    rows = []
    for name in names:
        for slider in sliders:
            start = time.time()
            ours = np.round(miniature(original, slider, slider, *LINES, weight=VARIANTS[name]) * 255).astype(int)
            photolab = read(ROOT / "exports" / f"{NIGHT[slider]}.jpg").astype(int)
            for zone, band in ZONES.items():
                difference = ours[band] - photolab[band]
                rows.append(dict(weights=name, blur=slider, zone=zone, mean_gap=round(np.abs(difference).mean(), 2),
                                 mean_difference=round(difference.mean(), 2)))
                print(f"  {name:38} Blur {slider:3}  {zone:16} gap {rows[-1]['mean_gap']:5.2f}"
                      f"  ours minus PhotoLab {rows[-1]['mean_difference']:+6.2f}", flush=True)
            print(f"  ({time.time() - start:.0f} s)", flush=True)
    return rows


if __name__ == "__main__":
    if sys.argv[1:] == ["quick"]:
        run(["reciprocal, per colour"], [100])
    else:
        rows = run(list(VARIANTS), [50, 100])
        with open(RESULTS / "night_photo_more.csv", "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print("wrote intensity_results/night_photo_more.csv")

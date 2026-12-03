"""Our version of PhotoLab's Miniature Effect: the pseudo-code of the notes, in Python.

    python code/miniature.py

Applies it to the test images and to the night photo, with the same settings as the PhotoLab exports,
and stores the results under the same names, as PNG files, in the folder our_exports/. It takes about a minute.

Only the "Circular" shape is handled, and the maximum radius was measured on 4000 x 3000 images.
"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "our_exports"
MAX_RADIUS = 77                              # radius of the blur at Blur 100 beyond a dashed line, in pixels
SIDE = MAX_RADIUS + 1                        # width of the margin of zeros added to the left and right of the image
LINES = (300, 900, 2100, 2700)               # default heights of the four lines: 10, 30, 70 and 90 % of 3000


def weight(v):
    """How much a value v counts in the average: 1 for black (v = 0), 35 for white (v = 1), a straight line in between.

    35 is the weight of white that turns our checkerboard, half black and half white, into the 248 of PhotoLab's export.
    """
    return 1 + 34 * v


def weight_previous(v):
    """The first formula of the notes: 1 for black, 30 for white, and grays far below the straight line
    (2 for a mid-gray, 8 for a very light gray).

    Optional: the intensity experiment (analyze_intensity_tests.py) found it closer to PhotoLab than the
    straight line, on the checkerboards of grays and on the night photo. The straight line stays the default.
    """
    return 30 / (30 - 29 * v)


def running_sums(values):
    """Sums along every row, from left to right, after adding a margin of zeros on both sides."""
    return np.cumsum(np.pad(values, ((0, 0), (SIDE, SIDE), (0, 0))), axis=1)


def miniature(image, slider_top, slider_bottom, y1, y2, y3, y4, weight=weight):
    """Apply the effect to an image and return the result.

    image                      height x width x 3 values (red, green, blue), each from 0 (black) to 1 (white)
    slider_top, slider_bottom  the two Blur sliders, from 0 to 100
    y1 < y2 < y3 < y4          heights of the four lines of the tool, in pixels from the top:
                               dashed, solid, solid, dashed
    weight                     how much a value counts in the average: weight (default) or weight_previous
    """
    height, width, _ = image.shape

    # The neighbours of a pixel form a disc D. On each row that crosses D, they are the pixels from
    # column x - half to column x + half. To add them up quickly we use running sums: the sum of a
    # segment of a row is the running sum at its right end minus the running sum just before its left end.
    # The margin of zeros lets a segment stick out of the image: what is outside counts for nothing.
    w = weight(image)
    sums_w = running_sums(w)
    sums_wv = running_sums(w * image)

    output = image.copy()
    for y in range(height):
        if y < y2:
            strength, slider = min(1, (y2 - y) / (y2 - y1)), slider_top
        elif y > y3:
            strength, slider = min(1, (y - y3) / (y4 - y3)), slider_bottom
        else:
            strength, slider = 0, 0
        radius = MAX_RADIUS * (slider / 100) * strength
        if radius == 0:
            continue                                         # this row keeps its original pixels

        total_wv = np.zeros((width, 3))                      # for every pixel of the row: sum over D of weight(v) x v
        total_w = np.zeros((width, 3))                       # and sum over D of weight(v)
        for dy in range(-int(radius), int(radius) + 1):      # the rows that cross D
            if 0 <= y + dy < height:                         # only the pixels of the image count
                half = int(np.sqrt(radius ** 2 - dy ** 2))
                right = slice(SIDE + half, SIDE + half + width)
                left = slice(SIDE - half - 1, SIDE - half - 1 + width)
                total_wv += sums_wv[y + dy, right] - sums_wv[y + dy, left]
                total_w += sums_w[y + dy, right] - sums_w[y + dy, left]
        output[y] = total_wv / total_w
    return output


def apply(source, name, slider):
    """Read an image, apply the effect with both sliders at the same value, save the result in our_exports/."""
    image = np.asarray(Image.open(ROOT / source).convert("RGB")) / 255
    result = miniature(image, slider, slider, *LINES)
    OUT.mkdir(exist_ok=True)
    Image.fromarray(np.round(result * 255).astype(np.uint8)).save(OUT / name)
    print(f"wrote our_exports/{name}")


if __name__ == "__main__":
    apply("test_images/checkerboard.tif", "checkerboard_100.png", 100)
    apply("test_images/column.tif", "column_100.png", 100)
    for slider in [25, 50, 75, 100]:
        apply("test_images/disc.tif", f"disc_{slider:03d}.png", slider)
    apply("nuit.jpg", "nuitN01_flou50.png", 50)
    apply("nuit.jpg", "nuitN02_flou100.png", 100)

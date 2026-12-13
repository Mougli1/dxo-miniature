"""Going further: the miniature effect for any image size and for polygon-shaped blur, and the gap between two images.

    python code/going_further.py spot  IMAGE [--row Y]
        width of the blurred spot of a single disc, on the row of its centre (pixels above half the brightest value)
    python code/going_further.py run   INPUT OUTPUT [--blur 100] [--radius R] [--shape circular|6|9] [--scale S] [--rotation DEG]
                                       [--shift F] [--weight line|reciprocal]
        apply our effect to INPUT and save OUTPUT (8-bit PNG)
    python code/going_further.py gap   OURS REFERENCE
        mean gap between two images, in levels from 0 to 255, in the top blurred zone, the sharp band and the bottom one

Images: JPEG, PNG or TIFF, 8 or 16 bits. The four lines are at 10, 30, 70 and 90 % of the height, as in miniature.py.
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from miniature import MAX_RADIUS, weight, weight_previous

LINE_SHARES = (0.1, 0.3, 0.7, 0.9)
WEIGHTS = {"line": weight, "reciprocal": weight_previous}


def read(path):
    """Pixels between 0 and 1 (height x width x 3), from the full 8 or 16 bits of the file."""
    path = Path(path)
    if path.suffix.lower() in (".tif", ".tiff"):
        import tifffile
        pixels = tifffile.imread(path)[..., :3]
    else:
        pixels = np.asarray(Image.open(path).convert("RGB"))
    return pixels.astype(float) / (65535 if pixels.dtype == np.uint16 else 255)


def lines(height):
    return [round(share * height) for share in LINE_SHARES]


def segments(radius, shape="circular", scale=1.0, rotation=0.0):
    """The neighbourhood of a pixel, row by row: a list of (dy, left, right), the pixels from x + left to x + right.

    circular  a disc of radius `radius`, as in miniature.py
    6 or 9    a regular polygon with that many sides, whose corners are at scale x radius from the centre;
              one corner points up, turned by `rotation` degrees
    """
    if shape == "circular":
        r = int(radius)
        return [(dy, -int(np.sqrt(radius ** 2 - dy ** 2)), int(np.sqrt(radius ** 2 - dy ** 2))) for dy in range(-r, r + 1)]

    sides = int(shape)
    corner = scale * radius                                  # distance from the centre to a corner
    apothem = corner * np.cos(np.pi / sides)                 # distance from the centre to the middle of a side
    # one corner points up (angle -90 degrees, the y axis goes down); each side is perpendicular to the direction
    # half-way between two corners
    normals = -np.pi / 2 + np.radians(rotation) + np.pi / sides + 2 * np.pi * np.arange(sides) / sides
    c, s = np.cos(normals), np.sin(normals)
    rows = []
    for dy in range(-int(np.ceil(corner)), int(np.ceil(corner)) + 1):
        # inside the polygon: x cos(a) + dy sin(a) <= apothem for every side a
        bound = apothem - dy * s
        if np.any((np.abs(c) < 1e-9) & (bound < 0)):
            continue
        right = np.min(bound[c > 1e-9] / c[c > 1e-9])
        left = np.max(bound[c < -1e-9] / c[c < -1e-9])
        left, right = int(np.ceil(left - 1e-9)), int(np.floor(right + 1e-9))
        if left <= right:
            rows.append((dy, left, right))
    return rows


def miniature(image, blur, max_radius=MAX_RADIUS, shape="circular", scale=1.0, rotation=0.0, shift=0.0, weight=weight):
    """Same algorithm as miniature.py (same blur above and below), with a radius and a shape to choose.

    shift: the blurred spot moves down by shift x radius pixels (PhotoLab's 9-blade spot is 4 pixels low at radius 77).
    """
    height, width, _ = image.shape
    y1, y2, y3, y4 = lines(height)
    side = int(np.ceil(max_radius * max(scale, 1))) + 2      # margin of zeros on the left and right
    w = weight(image)
    sums_w = np.cumsum(np.pad(w, ((0, 0), (side, side), (0, 0))), axis=1)
    sums_wv = np.cumsum(np.pad(w * image, ((0, 0), (side, side), (0, 0))), axis=1)

    output = image.copy()
    cache = {}
    for y in range(height):
        if y < y2:
            strength = min(1, (y2 - y) / (y2 - y1))
        elif y > y3:
            strength = min(1, (y - y3) / (y4 - y3))
        else:
            continue                                         # the sharp band keeps its pixels
        radius = max_radius * (blur / 100) * strength
        if radius == 0:
            continue
        key = round(radius, 3)
        if key not in cache:
            cache[key] = segments(radius, shape, scale, rotation)
        down = int(round(shift * radius))
        total_wv = np.zeros((width, 3))
        total_w = np.zeros((width, 3))
        for dy, left, right in cache[key]:
            if 0 <= y + dy - down < height:
                r = slice(side + right, side + right + width)
                l = slice(side + left - 1, side + left - 1 + width)
                total_wv += sums_wv[y + dy - down, r] - sums_wv[y + dy - down, l]
                total_w += sums_w[y + dy - down, r] - sums_w[y + dy - down, l]
        output[y] = total_wv / total_w
    return output


def spot_width(image, row):
    values = image[row, :, 1]
    return int((values > values.max() / 2).sum())


def gaps(ours, reference):
    """Mean gap (0 to 255) in the top blurred zone, the sharp band and the bottom blurred zone."""
    _, y2, y3, _ = lines(ours.shape[0])
    difference = np.abs(np.round(ours * 255) - np.round(reference * 255))
    return {"top": difference[:y2].mean(), "sharp band": difference[y2:y3].mean(), "bottom": difference[y3:].mean()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["spot", "run", "gap"])
    parser.add_argument("paths", nargs="+")
    parser.add_argument("--row", type=int)
    parser.add_argument("--blur", type=float, default=100)
    parser.add_argument("--radius", type=float, default=MAX_RADIUS)
    parser.add_argument("--shape", default="circular")
    parser.add_argument("--scale", type=float, default=1.0)
    parser.add_argument("--rotation", type=float, default=0.0)
    parser.add_argument("--shift", type=float, default=0.0)
    parser.add_argument("--weight", choices=list(WEIGHTS), default="line")
    args = parser.parse_args()

    if args.command == "spot":
        image = read(args.paths[0])
        row = args.row if args.row is not None else int(np.argmax(image[..., 1].max(axis=1)))
        print(f"spot width on row {row}: {spot_width(image, row)} pixels")
    elif args.command == "run":
        result = miniature(read(args.paths[0]), args.blur, args.radius, args.shape, args.scale, args.rotation, args.shift,
                            WEIGHTS[args.weight])
        Image.fromarray(np.round(result * 255).astype(np.uint8)).save(args.paths[1])
        print(f"wrote {args.paths[1]}")
    else:
        for zone, value in gaps(read(args.paths[0]), read(args.paths[1])).items():
            print(f"  {zone:11} {value:5.2f}")

"""Make the test images of the intensity experiment, in the folder intensity_images/.

    python code/generate_intensity_tests.py

Each image is a checkerboard of two gray levels, 4000 x 3000 pixels like the other test images,
saved as an RGB TIFF with the sRGB profile, the same way as make_test_images.py does.

checker4_000_032.tif ... checker4_000_255.tif   black and one gray, squares of 4 pixels: used to measure
                                                 the weight of each gray (eight images)
checker50_000_255.tif                            black and white, squares of 50 pixels: the same pattern as
                                                 test_images/checkerboard.tif, to link with the old result
checker4_064_192.tif, checker4_128_255.tif,      two levels that are not black: kept aside, never used to set
checker4_064_255.tif                             a weight, only to check the predictions
white25.tif, white75.tif                         optional: 25 % and 75 % of white pixels instead of 50 %

Squares of 4 pixels: the blur disc at Blur 100 (radius 77) then covers about 1,160 squares, so the share of
each level inside it stays very close to one half wherever the disc is. With squares of 50 pixels it covers
only about 7 squares, and that share changes from one pixel to the next.
"""
from pathlib import Path

import numpy as np
from PIL import Image, ImageCms

from make_test_images import WIDTH, HEIGHT, x, y

OUT = Path(__file__).resolve().parents[1] / "intensity_images"

BLACK_AND_GRAY = [32, 64, 96, 128, 160, 192, 224, 255]     # the gray paired with black, one image each
HELD_OUT = [(64, 192), (128, 255), (64, 255)]               # pairs kept aside to check the predictions
SHARE_OF_WHITE = {"white25": 1, "white75": 3}               # white squares out of every 4 (optional images)


def checkerboard(low, high, square=4):
    """Squares of `square` pixels, `low` and `high` alternating: exactly half of each level."""
    return np.where((x // square + y // square) % 2 == 0, high, low).astype(np.uint8)


def share_pattern(white_out_of_4, square=4):
    """Blocks of 2 x 2 squares in which `white_out_of_4` squares are white and the others black."""
    position = 2 * ((y // square) % 2) + (x // square) % 2       # 0, 1, 2, 3: which square of the block
    order = np.array([0, 3, 1, 2])                                # white squares are added in this order
    return np.where(order[position] < white_out_of_4, 255, 0).astype(np.uint8)


def images():
    """Name and pixels of every image of the experiment."""
    for gray in BLACK_AND_GRAY:
        yield f"checker4_000_{gray:03d}.tif", checkerboard(0, gray)
    yield "checker50_000_255.tif", checkerboard(0, 255, square=50)
    for low, high in HELD_OUT:
        yield f"checker4_{low:03d}_{high:03d}.tif", checkerboard(low, high)
    for name, white in SHARE_OF_WHITE.items():
        yield f"{name}.tif", share_pattern(white)


def save(name, image):
    """Save a gray image as an RGB TIFF that carries the sRGB colour profile (as in make_test_images.py)."""
    OUT.mkdir(exist_ok=True)
    rgb = np.stack([image, image, image], axis=-1)
    srgb = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    Image.fromarray(rgb).save(OUT / name, compression="tiff_lzw", icc_profile=srgb)
    print(f"wrote intensity_images/{name}")


if __name__ == "__main__":
    for name, image in images():
        save(name, image)

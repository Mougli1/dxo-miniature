"""Intensity experiment: how PhotoLab mixes light and dark pixels inside the blur.

    python code/analyze_intensity_tests.py predict       before any export: what each model predicts
    python code/analyze_intensity_tests.py collect off   after exporting the test images with the effect off
    python code/analyze_intensity_tests.py collect on    after exporting them with the effect on (Blur 100)
    python code/analyze_intensity_tests.py analyze       measurements, weights, fitted models, comparison, figure
    python code/analyze_intensity_tests.py night         night photo: miniature.py with both weight formulas
    python code/analyze_intensity_tests.py check         numerical checks of the formulas used here

Folders
  intensity_images/            the test images, written by generate_intensity_tests.py
  intensity_exports/off, on/   PhotoLab's 16-bit TIFF exports, moved there by "collect" (not in git: 72 MB each)
  intensity_settings/off, on/  a copy of PhotoLab's .dop settings file of every image, taken by "collect"
  intensity_results/           CSV tables: predictions, measurements, weights, fitted models, comparison

Values are handled between 0 (black) and 1 (white), computed from the full 16 bits of the exports.
They are written on the 0 to 255 scale only in the tables, to compare with the rest of the notes.

Two families of models are compared, for a neighbourhood whose pixels have the values t_i:
  weighted mean      m = sum w(t_i) t_i / sum w(t_i)       light pixels may count more (weight w)
  transformed mean   m = f_inv( mean of f(t_i) )          values are changed by f, averaged, changed back
"""
import csv
import re
import shutil
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from generate_intensity_tests import BLACK_AND_GRAY, HELD_OUT, checkerboard, share_pattern
from make_test_images import DISC_X, DISC_Y, disc_image
from miniature import MAX_RADIUS

ROOT = Path(__file__).resolve().parents[1]
IMAGES = ROOT / "intensity_images"
EXPORTS = ROOT / "intensity_exports"
SETTINGS = ROOT / "intensity_settings"
RESULTS = ROOT / "intensity_results"
OLD_EXPORTS = ROOT / "test_exports"
FIGURES = ROOT / "en" / "figures"

# Regions where the blur is at its strongest (rows 0 to 300 and 2700 to 2999 with the default lines) and
# the blur disc (radius 77) stays inside the image. Rows and columns are counted from 0 at the top left,
# and both ends are included: "top" is rows 80 to 295 and columns 80 to 3920.
REGIONS = {
    "top": (slice(80, 296), slice(80, 3921)),
    "bottom": (slice(2705, 2921), slice(80, 3921)),
}
# The same, further from the lines and from the borders, to check that the choice of region does not matter.
NARROW_REGIONS = {
    "top": (slice(120, 261), slice(400, 3601)),
    "bottom": (slice(2740, 2881), slice(400, 3601)),
}
SHARP_BAND = slice(900, 2100)                      # between the two solid lines: should be unchanged

GAMMA_OLD = np.log(0.5) / np.log(248 / 255)        # the power that turns the old checkerboard (0 and 255) into 248
DISC_SLIDERS = [25, 50, 75, 100]
DISC_MEASURED = {25: 236, 50: 181, 75: 121, 100: 87}   # centre of the disc in test_exports/ (read again in "analyze")


# ---------------------------------------------------------------- the models
def weighted_mean(w):
    """Mix of values `levels`, present in proportions `shares`, where a value t counts with weight w(t)."""
    def mix(levels, shares):
        levels, shares = np.asarray(levels, float), np.asarray(shares, float)
        weights = shares * w(levels)
        return float((weights * levels).sum() / weights.sum())
    return mix


def transformed_mean(f, f_inv):
    """Mix of values `levels`, present in proportions `shares`: change by f, average, change back by f_inv."""
    def mix(levels, shares):
        levels, shares = np.asarray(levels, float), np.asarray(shares, float)
        return float(f_inv((shares * f(levels)).sum() / shares.sum()))
    return mix


def srgb_to_linear(t):
    t = np.asarray(t, float)
    return np.where(t <= 0.04045, t / 12.92, ((t + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(v):
    v = np.asarray(v, float)
    return np.where(v <= 0.0031308, 12.92 * v, 1.055 * np.abs(v) ** (1 / 2.4) - 0.055)


def power_transform(gamma):
    return transformed_mean(lambda t: t ** gamma, lambda v: v ** (1 / gamma))


# The models as they stood before the new exports. Their numbers come from earlier work, not from the new data.
FIXED_MODELS = {
    "uniform": dict(mix=weighted_mean(lambda t: np.ones_like(t)), weight=lambda t: np.ones_like(t),
                    formula="w(t) = 1"),
    "current linear": dict(mix=weighted_mean(lambda t: 1 + 34 * t), weight=lambda t: 1 + 34 * t,
                           formula="w(t) = 1 + 34 t"),
    "previous reciprocal": dict(mix=weighted_mean(lambda t: 30 / (30 - 29 * t)), weight=lambda t: 30 / (30 - 29 * t),
                                formula="w(t) = 30 / (30 - 29 t)"),
    "power transform": dict(mix=power_transform(GAMMA_OLD), weight=None,
                            formula=f"f(t) = t^{GAMMA_OLD:.1f}, gamma set by the old 248"),
    "sRGB linear light": dict(mix=transformed_mean(srgb_to_linear, linear_to_srgb), weight=None,
                              formula="f = sRGB decoding (baseline)"),
}


# ---------------------------------------------------------------- the images and the share of each level in the blur
def disc_offsets(radius):
    """Offsets (dy, dx) of the neighbours of a pixel, with the same rule as miniature.py."""
    dys, dxs = [], []
    for dy in range(-int(radius), int(radius) + 1):
        half = int(np.sqrt(radius ** 2 - dy ** 2))
        dxs.extend(range(-half, half + 1))
        dys.extend([dy] * (2 * half + 1))
    return np.array(dys), np.array(dxs)


def share_in_blur(tile, radius=MAX_RADIUS):
    """For a pattern that repeats every tile.shape pixels: share of the bright level inside the blur disc,
    for every position of the disc. Returns the lowest, mean and highest share."""
    period = tile.shape[0]
    dy, dx = disc_offsets(radius)
    kernel = np.zeros((period, period))
    np.add.at(kernel, (dy % period, dx % period), 1)
    share = np.real(np.fft.ifft2(np.fft.fft2(tile) * np.fft.fft2(kernel / kernel.sum())))
    return share.min(), share.mean(), share.max()


def disc_share(slider):
    """Share of white inside the blur disc centred on the white disc of test_images/disc.tif."""
    dy, dx = disc_offsets(MAX_RADIUS * slider / 100)
    image = disc_image()
    return (image[DISC_Y[0] + dy, DISC_X + dx] == 255).mean()


def experiment_images():
    """Every image of the experiment: name, group, the two levels (0 to 255) and the share of the bright one."""
    rows = [dict(image=f"checker4_000_{g:03d}", group="black and gray", low=0, high=g, share=0.5)
            for g in BLACK_AND_GRAY]
    rows.append(dict(image="checker50_000_255", group="old checkerboard", low=0, high=255, share=0.5))
    rows += [dict(image=f"checker4_{a:03d}_{b:03d}", group="held out", low=a, high=b, share=0.5) for a, b in HELD_OUT]
    rows += [dict(image="white25", group="share of white", low=0, high=255, share=0.25),
             dict(image="white75", group="share of white", low=0, high=255, share=0.75)]
    return rows


def disc_rows():
    """The existing disc exports (8 bits, Blur 25 to 100): the share of white comes from the blur disc."""
    return [dict(image=f"disc_{s:03d}", group="disc", low=0, high=255, share=disc_share(s)) for s in DISC_SLIDERS]


def pattern_tile(row):
    """One period of the pattern of an image, with 1 for the bright level and 0 for the dark one."""
    if row["image"].startswith("white"):
        return (share_pattern({"white25": 1, "white75": 3}[row["image"]])[:8, :8] > 0).astype(float)
    square = 50 if row["image"].startswith("checker50") else 4
    return checkerboard(0, 1, square)[: 2 * square, : 2 * square].astype(float)


# ---------------------------------------------------------------- reading images and settings
def read_image(path):
    """Pixels between 0 and 1 (height x width x 3), from the full 8 or 16 bits of the file, and the bit depth."""
    path = Path(path)
    try:
        import tifffile
        pixels = tifffile.imread(path)
    except Exception:                                   # compressed TIFF that tifffile cannot decode here
        import cv2
        pixels = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if pixels is None:
            raise
        pixels = pixels[..., ::-1]                      # OpenCV gives blue, green, red
    pixels = pixels[..., :3]
    bits = 16 if pixels.dtype == np.uint16 else 8
    return pixels.astype(float) / (2 ** bits - 1), bits


TOKENS = re.compile(r'\s*(?:([{}=,])|"((?:[^"\\]|\\.)*)"|(true|false)\b|([A-Za-z_]\w*)|(-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?))')


def read_dop(path):
    """Read PhotoLab's .dop file (a Lua table) into Python dicts and lists."""
    text, tokens, pos = Path(path).read_text(encoding="utf-8"), [], 0
    while pos < len(text.rstrip()):
        match = TOKENS.match(text, pos)
        if not match:
            raise ValueError(f"cannot read {path} at character {pos}")
        sign, string, boolean, name, number = match.groups()
        tokens.append(("sign", sign) if sign else ("value", string) if string is not None
                      else ("value", boolean == "true") if boolean else ("name", name) if name
                      else ("value", float(number)))
        pos = match.end()

    def value(i):
        kind, item = tokens[i]
        if (kind, item) != ("sign", "{"):
            return item, i + 1
        keyed, listed, i = {}, [], i + 1
        while tokens[i] != ("sign", "}"):
            if tokens[i][0] == "name" and tokens[i + 1] == ("sign", "="):
                keyed[tokens[i][1]], i = value(i + 2)
            else:
                item, i = value(i)
                listed.append(item)
            if tokens[i] == ("sign", ","):
                i += 1
        return (keyed if keyed or not listed else listed), i + 1

    return value(2)[0]                                  # skip "Sidecar ="


def effective_settings(dop):
    """The settings PhotoLab applies: those of the preset (Base), replaced by what was changed (Overrides)."""
    settings = dop["Source"]["Items"][0]["Settings"]
    return {**settings["Base"], **settings.get("Overrides", {})}, settings.get("AppliedPresetDisplayName", "")


def settings_problems(path, effect_on):
    """What, in a .dop file, differs from the protocol. Returns a list of sentences (empty when all is right)."""
    values, preset = effective_settings(read_dop(path))
    problems = []
    if preset != "6 - No correction":
        problems.append(f"preset is '{preset}'")
    if values.get("TiltShiftActive") != effect_on:
        problems.append(f"Miniature Effect is {'off' if effect_on else 'on'}")
    allowed = {"TiltShiftActive", "ColorIntentAutoActive"}    # the second one is set by the No correction preset
    others = sorted(k for k, v in values.items() if k.endswith("Active") and v is True and k not in allowed)
    if others:
        problems.append("other corrections are on: " + ", ".join(others))
    if effect_on:
        if values.get("TiltShiftBlurShapeID") != "Circular_medium":
            problems.append(f"shape is {values.get('TiltShiftBlurShapeID')}")
        expected = {"TiltShiftGradient2": ((0.5, 0.3), (0.5, 0.1)), "TiltShiftGradient1": ((0.5, 0.7), (0.5, 0.9))}
        for key, (solid, dashed) in expected.items():
            line = values.get(key, {})
            if not np.allclose(line.get("NoCorrectionPoint", []), solid, atol=1e-4) or \
               not np.allclose(line.get("FullCorrectionPoint", []), dashed, atol=1e-4):
                problems.append(f"lines moved ({key}: {line.get('NoCorrectionPoint')} {line.get('FullCorrectionPoint')})")
            if abs(line.get("BlurRadius", -1) - 100) > 1e-6:
                problems.append(f"Blur is {line.get('BlurRadius')} in {key}")
    return problems


# ---------------------------------------------------------------- weights
def weight_ratio(a, b, m, share=0.5):
    """w(b) / w(a) for a mix of a and b (share of b: `share`) that came out as m.

    From m = ((1 - p) a w(a) + p b w(b)) / ((1 - p) w(a) + p w(b)). It is not defined when m is not
    strictly between a and b, and it changes very fast when m comes close to b: returns nan then."""
    if not min(a, b) < m < max(a, b):
        return float("nan")
    return (1 - share) * (m - a) / (share * (b - m))


def write_csv(name, rows):
    RESULTS.mkdir(exist_ok=True)
    with open(RESULTS / name, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote intensity_results/{name}")


def level(t):
    """A value between 0 and 1, written on the 0 to 255 scale with 2 decimals."""
    return round(255 * float(t), 2)


# ---------------------------------------------------------------- commands
def predict():
    """What each model predicts, from the nominal levels of the images, before any export."""
    rows = []
    for image in experiment_images() + disc_rows():
        levels, shares = (image["low"] / 255, image["high"] / 255), (1 - image["share"], image["share"])
        for name, model in FIXED_MODELS.items():
            rows.append(dict(image=image["image"], group=image["group"], low=image["low"], high=image["high"],
                             share=round(image["share"], 5), model=name, predicted=level(model["mix"](levels, shares))))
    write_csv("predictions.csv", rows)

    print("\nShare of the bright level inside the blur disc at Blur 100 (lowest, mean, highest over all positions)")
    for image in experiment_images():
        if image["group"] in ("black and gray",) and image["high"] != 255:
            continue
        low, mean, high = share_in_blur(pattern_tile(image))
        print(f"  {image['image']:18} nominal {image['share']:.3f}   {low:.4f} {mean:.4f} {high:.4f}")
    print("  disc (existing)    " + "   ".join(f"Blur {s}: {disc_share(s):.4f}" for s in DISC_SLIDERS))

    names = list(FIXED_MODELS)
    print("\nPredictions on the 0 to 255 scale\n  " + f"{'image':18}" + "".join(f"{n:>22}" for n in names))
    table = {(r["image"], r["model"]): r["predicted"] for r in rows}
    for image in experiment_images() + disc_rows():
        print(f"  {image['image']:18}" + "".join(f"{table[image['image'], n]:22.1f}" for n in names))


def collect(stage):
    """Move PhotoLab's exports (name_DxO.tif, next to the images) and copy the .dop files, then check them."""
    effect_on = stage == "on"
    (EXPORTS / stage).mkdir(parents=True, exist_ok=True)
    (SETTINGS / stage).mkdir(parents=True, exist_ok=True)
    for image in experiment_images():
        name = image["image"]
        exports = sorted(IMAGES.glob(f"{name}_DxO*.tif"))
        if len(exports) != 1:
            print(f"  {name}: {len(exports)} exports found next to the image, expected 1: skipped")
            continue
        pixels, bits = read_image(exports[0])
        shutil.move(exports[0], EXPORTS / stage / f"{name}.tif")
        shutil.copy(IMAGES / f"{name}.tif.dop", SETTINGS / stage / f"{name}.dop")
        problems = settings_problems(SETTINGS / stage / f"{name}.dop", effect_on)
        if bits != 16:
            problems.append(f"{bits}-bit export")
        if pixels.shape != (3000, 4000, 3):
            problems.append(f"size {pixels.shape}")
        print(f"  {name}: {'OK' if not problems else 'PROBLEM: ' + '; '.join(problems)}")


def measure(image):
    """Reference levels (effect off) and statistics of the blurred regions (effect on) for one image."""
    name = image["image"]
    original = np.asarray(Image.open(IMAGES / f"{name}.tif").convert("RGB")).astype(float) / 255
    off, _ = read_image(EXPORTS / "off" / f"{name}.tif")
    on, _ = read_image(EXPORTS / "on" / f"{name}.tif")
    bright = original[..., 0] == image["high"] / 255
    rows = []
    for regions, label in ((REGIONS, ""), (NARROW_REGIONS, " narrow")):
        for side, (ys, xs) in regions.items():
            values = on[ys, xs].mean(axis=-1)               # the three channels, averaged
            channels = on[ys, xs].reshape(-1, 3).mean(axis=0)
            rows.append(dict(
                image=name, group=image["group"], region=side + label, share=image["share"],
                low_reference=level(off[ys, xs][~bright[ys, xs]].mean()),
                high_reference=level(off[ys, xs][bright[ys, xs]].mean()),
                off_vs_input_max_gap=level(np.abs(off - original).max()),
                sharp_band_max_change=level(np.abs(on[SHARP_BAND] - off[SHARP_BAND]).max()),
                mean=level(values.mean()), median=level(np.median(values)), std=level(values.std()),
                min=level(values.min()), max=level(values.max()),
                p01=level(np.percentile(values, 1)), p99=level(np.percentile(values, 99)),
                channel_spread=level(channels.max() - channels.min())))
    return rows


def disc_measurements():
    """Centre value of the existing disc exports (8 bits), as in read_test_exports.py."""
    from read_test_exports import read
    return {f"disc_{s:03d}": read(OLD_EXPORTS / f"disc_{s:03d}.tif")[DISC_Y[0], DISC_X, 1] / 255 for s in DISC_SLIDERS}


def fit_models(fit_rows):
    """Models whose parameters are set on the black and gray checkerboards only. Returns name -> model."""
    a = np.array([r["low_reference"] for r in fit_rows]) / 255
    b = np.array([r["high_reference"] for r in fit_rows]) / 255
    m = np.array([r["mean"] for r in fit_rows]) / 255

    def best(predicted, grids):
        """Parameters of the grid with the smallest squared gap to the measurements."""
        error = ((predicted - m) ** 2).sum(axis=-1)
        index = np.unravel_index(np.argmin(error), error.shape)
        return [grid[i] for grid, i in zip(grids, index)]

    def balanced(wa, wb):
        return (a * wa + b * wb) / (wa + wb)

    models = {}
    ratios = np.logspace(0, 3, 1201)
    r, = best(balanced(1 + (ratios[:, None] - 1) * a, 1 + (ratios[:, None] - 1) * b), [ratios])
    models["linear, refitted"] = dict(mix=weighted_mean(lambda t, r=r: 1 + (r - 1) * t),
                                      weight=lambda t, r=r: 1 + (r - 1) * t, formula=f"w(t) = 1 + {r - 1:.2f} t")

    ratios, powers = np.logspace(0, 3, 601), np.logspace(-1.5, 1.5, 601)
    R, G = ratios[:, None, None], powers[None, :, None]
    r, g = best(balanced(1 + (R - 1) * a ** G, 1 + (R - 1) * b ** G), [ratios, powers])
    models["power weighting, fitted"] = dict(mix=weighted_mean(lambda t, r=r, g=g: 1 + (r - 1) * t ** g),
                                             weight=lambda t, r=r, g=g: 1 + (r - 1) * t ** g,
                                             formula=f"w(t) = 1 + {r - 1:.2f} t^{g:.3f}")

    powers = np.logspace(-1, 2.5, 3501)[:, None]
    g, = best((((a ** powers) + (b ** powers)) / 2) ** (1 / powers), [powers[:, 0]])
    models["power transform, refitted"] = dict(mix=power_transform(g), weight=None, formula=f"f(t) = t^{g:.2f}")

    # piecewise straight lines through the measured weights (weight of black = 1)
    points = sorted([(0.0, 1.0)] + [(bi, weight_ratio(ai, bi, mi)) for ai, bi, mi in zip(a, b, m)])
    ts, ws = np.array(points).T

    def piecewise(t, ts=ts, ws=ws):
        return np.interp(t, ts, ws)
    models["piecewise, from the weights"] = dict(mix=weighted_mean(piecewise), weight=piecewise,
                                                 formula="straight lines between the measured weights")
    return models


def analyze():
    images = [i for i in experiment_images() if (EXPORTS / "on" / f"{i['image']}.tif").exists()
              and (EXPORTS / "off" / f"{i['image']}.tif").exists()]
    if not images:
        print("No exports in intensity_exports/off and intensity_exports/on yet: run 'collect off' and 'collect on' first.")
        return
    measurements = [row for image in images for row in measure(image)]
    write_csv("measurements.csv", measurements)

    # one value per image: the main regions, top and bottom together
    main = {}
    for image in images:
        rows = [r for r in measurements if r["image"] == image["image"] and r["region"] in ("top", "bottom")]
        main[image["image"]] = {**image, **{k: float(np.mean([r[k] for r in rows]))
                                            for k in ("low_reference", "high_reference", "mean")}}

    weights = []
    for r in measurements:
        if r["low_reference"] < 1:                          # black background: weight of black = 1
            a, b, m = r["low_reference"], r["high_reference"], r["mean"]
            weights.append(dict(image=r["image"], group=r["group"], region=r["region"], gray=round(b, 2),
                                weight=round(weight_ratio(a, b, m, r["share"]), 3),
                                weight_if_half_level_lower=round(weight_ratio(a, b, m - 0.5, r["share"]), 3),
                                weight_if_half_level_higher=round(weight_ratio(a, b, m + 0.5, r["share"]), 3)))
    write_csv("weights.csv", weights)

    fit_rows = [v for v in main.values() if v["group"] == "black and gray"]
    models = {**FIXED_MODELS, **fit_models(fit_rows)}
    write_csv("models.csv", [dict(model=n, fitted_on=("black and gray checkerboards" if n not in FIXED_MODELS
                                                       else "earlier work"), formula=m["formula"])
                             for n, m in models.items()])

    measured_disc = disc_measurements()
    comparison = []
    for row in list(main.values()) + [dict(r, low_reference=0.0, high_reference=255.0, mean=255 * measured_disc[r["image"]])
                                      for r in disc_rows()]:
        levels = (row["low_reference"] / 255, row["high_reference"] / 255)
        for name, model in models.items():
            predicted = level(model["mix"](levels, (1 - row["share"], row["share"])))
            comparison.append(dict(image=row["image"], group=row["group"], model=name, measured=round(row["mean"], 2),
                                   predicted=predicted, error=round(predicted - row["mean"], 2)))
    write_csv("comparison.csv", comparison)

    # Is there one weight per value? Then w(b) / w(a) measured on the checkerboard of a and b must equal
    # the ratio of the weights of b and a measured against black.
    against_black = {round(v["high_reference"]): weight_ratio(v["low_reference"], v["high_reference"], v["mean"])
                     for v in fit_rows}
    against_black[0] = 1.0
    consistency = []
    for v in main.values():
        if v["group"] != "held out":
            continue
        a, b = round(v["low_reference"]), round(v["high_reference"])
        consistency.append(dict(image=v["image"], measured_on_this_image=round(weight_ratio(v["low_reference"], v["high_reference"], v["mean"]), 3),
                                from_the_black_checkerboards=round(against_black[b] / against_black[a], 3),
                                previous_reciprocal=round(30 / (30 - 29 * b / 255) / (30 / (30 - 29 * a / 255)), 3)))
    write_csv("consistency.csv", consistency)
    print("\nw(b) / w(a): measured on the held-out image, from the black checkerboards, previous formula")
    for c in consistency:
        print(f"  {c['image']:18} {c['measured_on_this_image']:8.2f} {c['from_the_black_checkerboards']:8.2f} {c['previous_reciprocal']:8.2f}")

    print("\nGap between prediction and measurement, 0 to 255 scale: mean absolute, root mean square, largest")
    for group in ("black and gray", "held out", "old checkerboard", "share of white", "disc"):
        rows = [c for c in comparison if c["group"] == group]
        if not rows:
            continue
        print(f"  {group}{'  (used for fitting)' if group == 'black and gray' else ''}")
        for name in models:
            errors = np.array([c["error"] for c in rows if c["model"] == name])
            print(f"    {name:30} {np.abs(errors).mean():7.2f} {np.sqrt((errors ** 2).mean()):7.2f} {np.abs(errors).max():7.2f}")
    draw_weights(weights, models)


def draw_weights(weights, models):
    """Figure: the weight of each gray measured on the checkerboards, with the weight curves of the models."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from make_figures import font
    plt.rcParams.update({"font.family": font(), "font.size": 9})

    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    t = np.linspace(0, 1, 256)
    curves = [("current linear", "#257de0", "-"), ("previous reciprocal", "#f47230", "--"),
              ("power weighting, fitted", "#00b894", "-"), ("piecewise, from the weights", "#9c9c9c", ":")]
    for name, colour, style in curves:
        ax.plot(255 * t, models[name]["weight"](t), color=colour, linestyle=style, linewidth=1.6, label=name)
    # a power transform has no weight, but the formula of the weights gives the same value for every gray
    gamma = float(models["power transform, refitted"]["formula"].split("^")[1])
    ratio = 2 ** (-1 / gamma)
    ax.axhline(ratio / (1 - ratio), color="#f2a600", linestyle="-.", linewidth=1.6,
               label="power transform, refitted\n(same value for every gray)")
    points = [w for w in weights if w["group"] == "black and gray" and w["region"] in ("top", "bottom")]
    for side, marker, face in (("top", "o", "none"), ("bottom", "s", "#222222")):
        rows = [w for w in points if w["region"] == side]
        gray = np.array([w["gray"] for w in rows])
        value = np.array([w["weight"] for w in rows])
        low = value - np.array([w["weight_if_half_level_lower"] for w in rows])
        high = np.array([w["weight_if_half_level_higher"] for w in rows]) - value
        ax.errorbar(gray, value, yerr=[low, high], fmt=marker, color="#222222", markerfacecolor=face, markersize=5, capsize=2,
                    linewidth=1, label=f"measured, {side} of the image")
    ax.set_yscale("log")
    ax.set_yticks([0.5, 1, 2, 5, 10, 20, 50])
    ax.set_yticklabels(["0.5", "1", "2", "5", "10", "20", "50"])
    ax.set_xlabel("gray level paired with black (0 to 255)")
    ax.set_ylabel("weight, relative to black")
    ax.grid(True, which="major", color="#dddddd", linewidth=0.6)
    for spine in ("top", "right"):
        ax.spines[spine].set_visible(False)
    ax.legend(frameon=False, fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    fig.tight_layout()
    FIGURES.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIGURES / "fig_intensity_weights.png", dpi=200)
    print("wrote en/figures/fig_intensity_weights.png")


def night():
    """Night photo: our program with the two weight formulas, against PhotoLab's exports (as compare_with_photolab.py)."""
    from miniature import LINES, miniature, weight, weight_previous
    from read_test_exports import read
    original = read(ROOT / "nuit.jpg") / 255
    zones = {"top, blurred": slice(0, LINES[1]), "sharp band": slice(LINES[1], LINES[2]), "bottom, blurred": slice(LINES[2], None)}
    rows = []
    for label, w in (("current linear", weight), ("previous reciprocal", weight_previous)):
        for slider, name in ((50, "nuitN01_flou50"), (100, "nuitN02_flou100")):
            ours = np.round(miniature(original, slider, slider, *LINES, weight=w) * 255).astype(int)
            photolab = read(ROOT / "exports" / f"{name}.jpg").astype(int)
            for zone, band in zones.items():
                difference = ours[band] - photolab[band]
                rows.append(dict(weights=label, blur=slider, zone=zone, mean_gap=round(np.abs(difference).mean(), 2),
                                 mean_difference=round(difference.mean(), 2)))
                print(f"  {label:20} Blur {slider:3}  {zone:16} gap {rows[-1]['mean_gap']:5.2f}  ours minus PhotoLab {rows[-1]['mean_difference']:+6.2f}")
    write_csv("night_photo.csv", rows)


def check():
    """Numerical checks of the formulas, on known cases. Stops at the first one that fails."""
    for name, model in FIXED_MODELS.items():
        for t in (0.0, 0.25, 0.5, 1.0):
            assert abs(model["mix"]([t, t], [0.5, 0.5]) - t) < 1e-9, f"{name} changes a uniform value {t}"
    linear = FIXED_MODELS["current linear"]["mix"]
    scaled = weighted_mean(lambda t: 7 * (1 + 34 * t))
    assert abs(linear([0, 0.6], [0.5, 0.5]) - scaled([0, 0.6], [0.5, 0.5])) < 1e-12, "weights are not normalised"
    expected = {"current linear": 247.9, "previous reciprocal": 246.8, "power transform": 248.0, "sRGB linear light": 187.5}
    for name, value in expected.items():
        got = 255 * FIXED_MODELS[name]["mix"]([0, 1], [0.5, 0.5])
        assert abs(got - value) < 0.05, f"{name} gives {got:.2f} for black and white, not {value}"
    for gray in (32, 128, 224):
        t = gray / 255
        m = linear([0, t], [0.5, 0.5])
        assert abs(weight_ratio(0, t, m) - (1 + 34 * t)) < 1e-9, "the weight estimate does not invert the mix"
        m = linear([0, t], [0.75, 0.25])
        assert abs(weight_ratio(0, t, m, 0.25) - (1 + 34 * t)) < 1e-9, "the weight estimate fails with a share of 1/4"
    assert np.isnan(weight_ratio(0, 1, 1.0)) and np.isnan(weight_ratio(0, 1, 1.2)), "a weight is given when m reaches b"
    assert abs(disc_share(100) * len(disc_offsets(MAX_RADIUS)[0]) - 349) < 1e-6, "the disc does not hold 349 white pixels"
    low, _, high = share_in_blur(checkerboard(0, 1, 4)[:8, :8].astype(float))
    assert 0.49 < low and high < 0.51, "squares of 4 pixels are not balanced inside the blur"
    print("all checks passed")


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "predict":
        predict()
    elif command == "collect" and len(sys.argv) > 2 and sys.argv[2] in ("off", "on"):
        collect(sys.argv[2])
    elif command == "analyze":
        analyze()
    elif command == "night":
        night()
    elif command == "check":
        check()
    else:
        print(__doc__)

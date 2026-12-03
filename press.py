# /// script
# requires-python = ">=3.11"
# dependencies = ["numpy", "pillow"]
# ///
"""Halftone press: any photo in, a two-colour print out.

  uv run press.py sources/*.jpg                    every recipe in recipes/
  uv run press.py photo.jpg -r recipes/dusk.json   one recipe
  uv run press.py sources/*.jpg --sheet out/sheet.jpg
  uv run press.py --selftest
"""
import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

HERE = Path(__file__).parent

# A recipe is a JSON file overriding any of these.
DEFAULTS = {
    "paper": "#f1e6c8",  # colour where no ink lands
    "ink": "#1c2a6b",  # the ink's own colour
    "shadow": None,  # optional deeper colour where ink piles up; ink then sits at half coverage
    "lines": 290,  # dots across the long side, so the look is the same at any size
    "angle": 0,  # screen angle in degrees
    "dots": 0.6,  # 0 = smooth duotone, 1 = pure halftone
    "soft": 0.25,  # dot edge softness, i.e. how far the ink spreads
    "black": 1,  # percentile of the photo that becomes solid ink
    "white": 99,  # percentile that becomes bare paper
    "gamma": 1.0,  # above 1 pushes midtones toward ink
    "contrast": 1.0,  # S-curve strength, 0 = none
    "clarity": 0.3,  # local contrast
    "grain": 0.04,  # paper grain
    "mottle": 0.08,  # uneven ink laydown
}


def rgb(hex_colour):
    return np.array([int(hex_colour[i : i + 2], 16) for i in (1, 3, 5)], np.float32) / 255


def resize(a, size, how):
    return np.asarray(Image.fromarray(a.astype(np.float32)).resize(size, how))


def tone(L, r):
    """Photo luminance 0..1 -> the plate: levels, local contrast, gamma, S-curve."""
    h, w = L.shape
    lo, hi = np.percentile(L, [r["black"], r["white"]])
    L = np.clip((L - lo) / max(hi - lo, 1e-6), 0, 1)
    if r["clarity"]:
        low = resize(resize(L, (max(w // 48, 1), max(h // 48, 1)), Image.BOX), (w, h), Image.BICUBIC)
        L = np.clip(L + r["clarity"] * (L - low), 0, 1)
    L = L ** r["gamma"]
    if r["contrast"]:
        L = 0.5 + 0.5 * np.tanh(r["contrast"] * (2 * L - 1)) / np.tanh(r["contrast"])
    return L


def screen(d, lines, angle, soft):
    """Darkness 0..1 -> ink coverage 0..1 as round dots.

    Pure white stays clean paper, pure black stays solid ink, 50% grey prints
    50% ink. In between, soft edges add a little contrast: 1 / (1 - soft).
    """
    h, w = d.shape
    k = 2 * np.pi * lines / max(h, w)
    y, x = np.mgrid[:h, :w].astype(np.float32)
    t = np.radians(angle)
    s = np.cos((x * np.cos(t) + y * np.sin(t)) * k) + np.cos((y * np.cos(t) - x * np.sin(t)) * k)
    # The spot function is not uniformly distributed; rank-equalise it so
    # coverage tracks tone instead of bunching in the midtones.
    ranks = np.sort(s.ravel()[::97])
    s = np.interp(s, ranks, np.linspace(0, 1, ranks.size))
    soft = max(soft, 1e-3)
    return np.clip(0.5 + (d - (s * (1 - soft) + soft / 2)) / soft, 0, 1)


def press(img, r, long_side=2048, seed=0):
    img = ImageOps.exif_transpose(img).convert("RGB")
    img.thumbnail((long_side, long_side), Image.LANCZOS)
    d = 1 - tone(np.asarray(img.convert("L"), np.float32) / 255, r)
    h, w = d.shape
    rng = np.random.default_rng(seed)
    if r["mottle"]:
        blotch = resize(rng.random((h // 48 + 2, w // 48 + 2)), (w, h), Image.BICUBIC)
        d = np.clip(d * (1 - r["mottle"] * blotch), 0, 1)
    a = (1 - r["dots"]) * d + r["dots"] * screen(d, r["lines"], r["angle"], r["soft"])
    stops = np.array([rgb(r[k]) for k in ("paper", "ink", "shadow") if r[k]])
    xs = np.linspace(0, 1, len(stops))
    out = np.stack([np.interp(a, xs, stops[:, c]) for c in range(3)], -1).astype(np.float32)
    if r["grain"]:
        out = out * (1 + r["grain"] * rng.standard_normal((h, w, 1), np.float32))
    return Image.fromarray((np.clip(out, 0, 1) * 255).astype(np.uint8))


def load_recipe(path):
    r = json.loads(path.read_text())
    if unknown := set(r) - set(DEFAULTS):
        sys.exit(f"{path}: unknown recipe keys {sorted(unknown)}; valid keys are {sorted(DEFAULTS)}")
    return DEFAULTS | r


def sheet(rows, col_names, path, cell=(640, 400), pad=16, bg="#0b0d12"):
    """Contact sheet: one row per source, one column per recipe."""
    cw, ch = cell
    top = 40
    out = Image.new("RGB", (pad + len(col_names) * (cw + pad), top + len(rows) * (ch + pad)), bg)
    draw = ImageDraw.Draw(out)
    for c, name in enumerate(col_names):
        draw.text((pad + c * (cw + pad), 10), name, fill="#c9d1e0", font_size=20)
    for row, prints in enumerate(rows):
        for c, im in enumerate(prints):
            thumb = ImageOps.contain(im, cell, Image.LANCZOS)
            x = pad + c * (cw + pad) + (cw - thumb.width) // 2
            y = top + row * (ch + pad) + (ch - thumb.height) // 2
            out.paste(thumb, (x, y))
    path.parent.mkdir(parents=True, exist_ok=True)
    out.save(path, quality=92)


def render(job):
    src, r, size, dest = job
    with Image.open(src) as img:
        press(img, r, size).save(dest)
    return dest


def selftest():
    flat = lambda v: screen(np.full((240, 320), v, np.float32), 40, 15, 0.25)
    assert flat(0).max() == 0, "white must stay clean paper"
    assert flat(1).min() == 1, "black must stay solid ink"
    assert abs(flat(0.5).mean() - 0.5) < 0.02, f"50% grey printed {flat(0.5).mean():.3f}"
    means = [flat(v).mean() for v in np.linspace(0, 1, 11)]
    assert means == sorted(means), "coverage must rise with darkness"
    ramp = Image.fromarray(np.tile(np.linspace(0, 255, 320, dtype=np.uint8), (240, 1)))
    out = np.asarray(press(ramp, DEFAULTS | {"grain": 0, "mottle": 0}, 320), np.float32) / 255
    assert np.abs(out[:, -4:] - rgb(DEFAULTS["paper"])).max() < 0.02, "highlights must be paper colour"
    assert np.abs(out[:, :4] - rgb(DEFAULTS["ink"])).max() < 0.02, "shadows must be ink colour"
    print("selftest ok")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("sources", nargs="*", type=Path, help="photos to print")
    p.add_argument("-r", "--recipe", action="append", type=Path, help="recipe JSON, repeatable (default: all in recipes/)")
    p.add_argument("-o", "--out", type=Path, default=Path("out"), help="output folder (default: out/)")
    p.add_argument("--size", type=int, default=2048, help="long side in px (default: 2048)")
    p.add_argument("--sheet", type=Path, help="also write a contact sheet here: rows are sources, columns are recipes")
    p.add_argument("--selftest", action="store_true")
    args = p.parse_args()
    if args.selftest:
        return selftest()
    if not args.sources:
        p.error("give at least one source photo")
    recipes = args.recipe or sorted((HERE / "recipes").glob("*.json"))
    if not recipes:
        p.error("no recipes found; pass one with -r")
    loaded = [(path.stem, load_recipe(path)) for path in recipes]
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(src, r, args.size, args.out / f"{src.stem}__{name}.png") for src in args.sources for name, r in loaded]
    with ProcessPoolExecutor() as pool:  # one print per core
        for dest in pool.map(render, jobs):
            print(dest)
    if args.sheet:
        dests = [Image.open(job[3]) for job in jobs]
        rows = [dests[i : i + len(loaded)] for i in range(0, len(dests), len(loaded))]
        sheet(rows, [name for name, _ in loaded], args.sheet)
        print(args.sheet)


if __name__ == "__main__":
    main()

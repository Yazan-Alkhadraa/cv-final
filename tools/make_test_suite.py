"""Test-suite generator: many kinds of synthetic frames and clips, each with exact ground truth.

    python tools/make_test_suite.py --out data/suite
    python tools/make_test_suite.py --out data/suite --groups gaussian_noise motion_blur --bases 1
    python tools/make_test_suite.py --out data/suite --words CAT DOG TREE HOUSE --no-video

Layout of --out:
    words.txt        the word list used (one per line)      manifest.json   every file + its condition
    clean/           b00.png ...  CLEAN reference frames (use them for PSNR)
    <group>/         one folder per test group; every file has a .json with the truth + the condition
    videos/          mp4 clips with per-frame ground-truth corners

Every degraded frame is made from a clean one by adding ONE controlled defect, and its .json holds
"reference": "../clean/bNN.png", so PSNR(degraded, reference) is well defined.

Run any folder / clip with the app:
    python -m ar_wordsearch --source data/suite/gaussian_noise --words data/suite/words.txt --loop
    python -m ar_wordsearch --source data/suite/videos/rotating.mp4 --words data/suite/words.txt --loop
"""
import argparse
import json
import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from tools.make_synthetic import WORDS, make_letters, place_in_scene, render_sheet  # noqa: E402

W, H = 1280, 720
PNG = [cv2.IMWRITE_PNG_COMPRESSION, 3]

# ------------------------------------------------------------------ scenes
BASES = [dict(rows=12, cols=12, lines=False, angle=20),     # b00: plain 12x12
         dict(rows=10, cols=10, lines=True, angle=70),      # b01: 10x10 with cell lines
         dict(rows=14, cols=14, lines=False, angle=160)]    # b02: bigger, rotated almost upside-down


def build_scene(seed, rows, cols, words, lines=False):
    rng = np.random.default_rng(seed)
    usable = [w for w in words if len(w) <= min(rows, cols)]
    letters, placed = make_letters(rows, cols, usable, rng)
    sheet, corners = render_sheet(letters, lines, usable)
    return dict(seed=seed, rows=rows, cols=cols, letters=letters, placed=placed, words=usable,
                sheet=sheet, corners=corners)


def render(scene, angle, tilt=0.08, fill=0.9, noise=0.0, shade=0.0):
    """Same tilt for the same scene (fixed rng), so frames of one scene are comparable."""
    return place_in_scene(scene["sheet"], scene["corners"], np.random.default_rng(scene["seed"] + 1000),
                          angle=angle, tilt=tilt, fill=fill, noise=noise, shade=shade)


def truth_of(scene, corners, condition, reference=None):
    return dict(rows=scene["rows"], cols=scene["cols"], letters=scene["letters"], placed=scene["placed"],
                words=scene["words"], corners=np.asarray(corners).round(2).tolist(),
                condition=condition, reference=reference)


# ------------------------------------------------------------------ defects
def add_gaussian_noise(img, sigma, rng):
    return np.clip(img.astype(np.float32) + rng.normal(0, sigma, img.shape), 0, 255).astype(np.uint8)


def add_salt_pepper(img, amount, rng):
    out, r = img.copy(), rng.random(img.shape[:2])
    out[r < amount / 2] = 0
    out[(r >= amount / 2) & (r < amount)] = 255
    return out


def defocus(img, sigma):
    return cv2.GaussianBlur(img, (0, 0), sigma)


def motion_blur(img, length, angle):
    length = max(3, int(length) | 1)                      # odd kernel
    k = np.zeros((length, length), np.float32)
    k[length // 2, :] = 1.0
    c = (length - 1) / 2
    k = cv2.warpAffine(k, cv2.getRotationMatrix2D((c, c), angle, 1.0), (length, length))
    return cv2.filter2D(img, -1, k / k.sum())


def light_map(shape, strength, angle=20.0):
    """Multiplicative illumination map (H, W). <1 darkens, >1 brightens."""
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    if shape == "gradient":                               # one side darker than the other
        a = np.radians(angle)
        d = xx * np.cos(a) + yy * np.sin(a)
        d = (d - d.min()) / (d.max() - d.min())
        return 1.0 - strength * (1.0 - d)
    if shape == "vignette":                               # dark corners
        r = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2)) / np.sqrt(2)
        return 1.0 - strength * r ** 2
    if shape == "spot":                                   # bright hot spot (lamp / flash)
        return 1.0 + strength * np.exp(-((xx - 0.7 * W) ** 2 + (yy - 0.3 * H) ** 2) / (0.25 * W) ** 2)
    if shape == "shadow":                                 # soft diagonal shadow over part of the sheet
        d = xx / W * 0.8 + yy / H * 0.6
        return 1.0 - strength / (1.0 + np.exp(-(d - 0.7) / 0.04))
    raise ValueError(shape)


def apply_light(img, m):
    return np.clip(img.astype(np.float32) * m[..., None], 0, 255).astype(np.uint8)


def degrade(img, rng, p):
    k = p["kind"]
    if k == "noise":
        return add_gaussian_noise(img, p["sigma"], rng)
    if k == "sp":
        return add_salt_pepper(img, p["amount"], rng)
    if k == "blur":
        return defocus(img, p["sigma"])
    if k == "motion":
        return motion_blur(img, p["length"], p["angle"])
    if k == "light":
        return apply_light(img, light_map(p["shape"], p["strength"]))
    if k == "low":
        dark = apply_light(img, np.full((H, W), p["gain"], np.float32))
        return add_gaussian_noise(dark, p["sigma"], rng)
    if k == "combo":                                      # light -> blur -> motion -> noise -> impulses
        out = img
        if p.get("strength"):
            out = apply_light(out, light_map("gradient", p["strength"]))
        if p.get("blur"):
            out = defocus(out, p["blur"])
        if p.get("motion"):
            out = motion_blur(out, p["motion"], 30)
        if p.get("sigma"):
            out = add_gaussian_noise(out, p["sigma"], rng)
        if p.get("sp"):
            out = add_salt_pepper(out, p["sp"], rng)
        return out
    raise ValueError(k)


# One defect at a time, increasing strength. (label, parameters)
LEVELS = {
    "gaussian_noise": [(f"sigma{s:02d}", dict(kind="noise", sigma=s)) for s in (5, 10, 20, 35)],
    "salt_pepper": [(f"amount{int(a * 100):02d}pct", dict(kind="sp", amount=a)) for a in (0.01, 0.03, 0.06, 0.10)],
    "defocus_blur": [(f"sigma{s}", dict(kind="blur", sigma=s)) for s in (1, 2, 3, 5)],
    "motion_blur": [(f"len{n:02d}_ang{a:02d}", dict(kind="motion", length=n, angle=a))
                    for n, a in ((7, 0), (15, 0), (25, 0), (15, 45), (25, 90))],
    "uneven_light": [(f"{s}{int(v * 100):02d}", dict(kind="light", shape=s, strength=v))
                     for s, v in (("gradient", .3), ("gradient", .5), ("gradient", .7),
                                  ("vignette", .5), ("vignette", .8), ("spot", .8), ("shadow", .5))],
    "low_light": [(f"gain{int(g * 100):02d}", dict(kind="low", gain=g, sigma=s))
                  for g, s in ((0.6, 6), (0.4, 10), (0.25, 14))],
    "combined": [("mild", dict(kind="combo", strength=.3, blur=1, sigma=6)),
                 ("medium", dict(kind="combo", strength=.5, blur=1.5, motion=9, sigma=10)),
                 ("hard", dict(kind="combo", strength=.65, blur=2, motion=15, sigma=16, sp=.01))],
}
GEOMETRY = ["rotation", "grid_sizes", "scale", "tilt"]
GROUPS = GEOMETRY + list(LEVELS)


# ------------------------------------------------------------------ writing
class Writer:
    def __init__(self, out):
        self.out, self.items = Path(out), []

    def frame(self, group, name, img, truth):
        folder = self.out / group
        folder.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(folder / f"{name}.png"), img, PNG)
        (folder / f"{name}.json").write_text(json.dumps(truth))
        self.items.append(dict(group=group, file=f"{group}/{name}.png", condition=truth["condition"],
                               reference=truth["reference"]))


def geometry_groups(w, group, words, seed):
    base = dict(noise=2.0, shade=0.1)                     # a little realism; no PSNR reference needed
    if group == "rotation":
        scene = build_scene(seed + 20, 12, 12, words)
        for a in (0, 15, 30, 45, 60, 90, 135, 180, 225, 270):
            img, c = render(scene, a, **base)
            w.frame(group, f"angle{a:03d}", img, truth_of(scene, c, dict(angle=a)))
    elif group == "grid_sizes":
        for r, c_, lines in ((8, 8, False), (10, 10, False), (12, 12, False), (15, 15, False),
                             (8, 14, False), (14, 8, False), (12, 12, True)):
            scene = build_scene(seed + 30 + r + c_, r, c_, words, lines)
            img, c = render(scene, 25, **base)
            w.frame(group, f"{r}x{c_}{'_lines' if lines else ''}", img,
                    truth_of(scene, c, dict(rows=r, cols=c_, cell_lines=lines)))
    elif group == "scale":
        scene = build_scene(seed + 40, 12, 12, words)
        for f in (0.35, 0.5, 0.65, 0.8, 0.95):
            img, c = render(scene, 25, fill=f, **base)
            w.frame(group, f"fill{int(f * 100):02d}", img, truth_of(scene, c, dict(fill=f)))
    elif group == "tilt":
        scene = build_scene(seed + 50, 12, 12, words)
        for t in (0.0, 0.05, 0.10, 0.15, 0.20):
            img, c = render(scene, 25, tilt=t, **base)
            w.frame(group, f"tilt{int(t * 100):02d}", img, truth_of(scene, c, dict(tilt=t)))


def degraded_groups(w, group, cleans, seed):
    for bi, (scene, clean, corners) in enumerate(cleans):
        for k, (label, p) in enumerate(LEVELS[group]):
            rng = np.random.default_rng(seed * 1000 + bi * 100 + k)
            img = degrade(clean, rng, p)
            w.frame(group, f"b{bi:02d}_{label}", img,
                    truth_of(scene, corners, dict(p, base=f"b{bi:02d}"), reference=f"../clean/b{bi:02d}.png"))


# ------------------------------------------------------------------ videos
def write_video(out, name, scene, n, fps, step, description):
    path = out / f"{name}.mp4"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    if not writer.isOpened():
        print(f"warning: cannot create {path} (mp4v codec missing); video skipped")
        return None
    rng, corners_all = np.random.default_rng(scene["seed"] + 7), []
    for i in range(n):
        frame, c = step(i / max(1, n - 1), rng)
        writer.write(frame)
        corners_all.append(np.asarray(c).round(2).tolist())
    writer.release()
    (out / f"{name}.json").write_text(json.dumps(dict(
        rows=scene["rows"], cols=scene["cols"], letters=scene["letters"], placed=scene["placed"],
        words=scene["words"], corners_per_frame=corners_all, frames=n, fps=fps, description=description)))
    return path


def videos(out, words, seed, n, fps):
    out.mkdir(parents=True, exist_ok=True)
    scene = build_scene(seed + 60, 12, 12, words)
    real = dict(noise=2.0, shade=0.1)

    def clean(angle, fill=0.9):
        return render(scene, angle, fill=fill)             # noise-free; defects are added on top

    clips = {
        "still": ("sheet does not move", lambda t, r: render(scene, 20, **real)),
        "rotating": ("sheet turns 0 to 90 degrees", lambda t, r: render(scene, 90 * t, **real)),
        "zooming": ("sheet gets closer: fill 55% to 95%", lambda t, r: render(scene, 20 + 30 * t, fill=.55 + .4 * t, **real)),
        "shaky_motion_blur": ("hand shake: motion blur 1 to 25 px, changing direction",
                              lambda t, r: _shaky(clean, t, r)),
        "uneven_light_sweep": ("light direction sweeps round the sheet (gradient 60%)",
                               lambda t, r: _light_sweep(clean, t, r)),
        "noisy_low_light": ("dim light + sensor noise (gain 50%, sigma 14), sheet turning",
                            lambda t, r: _dark(clean, t, r)),
    }
    done = []
    for name, (text, step) in clips.items():
        if write_video(out, name, scene, n, fps, step, text):
            done.append(f"videos/{name}.mp4")
    return done


def _shaky(clean, t, rng):
    img, c = clean(30 + 40 * t)
    length = 1 + 2 * int(round(12 * abs(np.sin(6 * np.pi * t))))
    if length >= 3:
        img = motion_blur(img, length, 100 * t)
    return add_gaussian_noise(img, 3, rng), c


def _light_sweep(clean, t, rng):
    img, c = clean(25)
    img = apply_light(img, light_map("gradient", 0.6, angle=360 * t))
    return add_gaussian_noise(img, 3, rng), c


def _dark(clean, t, rng):
    img, c = clean(45 * t)
    img = apply_light(img, np.full((H, W), 0.5, np.float32))
    return add_gaussian_noise(img, 14, rng), c


# ------------------------------------------------------------------ main
def clean_words(raw):
    out, bad = [], []
    for word in raw:
        word = word.strip().upper()
        if not word:
            continue
        if not (word.isascii() and word.isalpha()):
            bad.append(word)
        elif word not in out:
            out.append(word)
    return out, bad


def make_parser():
    ap = argparse.ArgumentParser(description="Generate a varied synthetic test suite (frames, clips, truth).")
    ap.add_argument("--out", default="data/suite")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--groups", nargs="+", choices=GROUPS, metavar="GROUP",
                    help=f"only these groups (default all): {', '.join(GROUPS)}")
    ap.add_argument("--bases", type=int, default=2, choices=(1, 2, 3),
                    help="clean base sheets that the defects are applied to (default 2; 1 = smaller/faster)")
    ap.add_argument("--words", nargs="+", metavar="WORD")
    ap.add_argument("--words-from", metavar="FILE")
    ap.add_argument("--no-video", action="store_true")
    ap.add_argument("--video-frames", type=int, default=90)
    ap.add_argument("--fps", type=int, default=30)
    return ap


def main(argv=None):
    ap = make_parser()
    args = ap.parse_args(argv)
    raw = list(WORDS)
    if args.words_from:
        raw = Path(args.words_from).read_text(encoding="utf-8-sig").splitlines()
    if args.words:
        raw = args.words
    words, bad = clean_words(raw)
    if bad:
        ap.error(f"words must be A-Z only: {', '.join(bad)}")
    if not words:
        ap.error("no words given")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "words.txt").write_text("\n".join(words) + "\n", encoding="utf-8")
    groups = args.groups or GROUPS
    w = Writer(out)

    for g in groups:
        if g in GEOMETRY:
            geometry_groups(w, g, words, args.seed)

    if any(g in LEVELS for g in groups):
        cleans = []
        for bi, spec in enumerate(BASES[:args.bases]):
            scene = build_scene(args.seed + 10 + bi, spec["rows"], spec["cols"], words, spec["lines"])
            img, c = render(scene, spec["angle"])           # no noise, no shading: the PSNR reference
            w.frame("clean", f"b{bi:02d}", img, truth_of(scene, c, dict(base=f"b{bi:02d}", **spec)))
            cleans.append((scene, img, c))
        for g in groups:
            if g in LEVELS:
                degraded_groups(w, g, cleans, args.seed)

    clips = [] if args.no_video else videos(out / "videos", words, args.seed, args.video_frames, args.fps)

    counts = {}
    for item in w.items:
        counts[item["group"]] = counts.get(item["group"], 0) + 1
    (out / "manifest.json").write_text(json.dumps(dict(words=words, groups=counts, videos=clips,
                                                       items=w.items), indent=1))
    print(f"suite written to {out}  ({sum(counts.values())} frames, {len(clips)} videos)")
    for g, n in counts.items():
        print(f"  {g:16s} {n:3d} frames")
    for c in clips:
        print(f"  {c}")
    print(f"words: {out / 'words.txt'}")


if __name__ == "__main__":
    main()

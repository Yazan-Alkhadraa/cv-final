"""T1 part 2: noise and blur.  Gaussian vs Median vs Bilateral, Otsu vs Adaptive threshold, motion blur.

    python -m experiments.T1.noise_blur_benchmark --n 20              # all parts, about 2 to 4 minutes
    python -m experiments.T1.noise_blur_benchmark --n 4 --parts A     # quick look
Parts
  A  the filters alone: PSNR (higher = closer to the clean image) and time, for Gaussian / salt-and-pepper noise
  N  noise and reading: what the noise does to the binary image and to the letters, with each filter and threshold
  B  uneven lighting: what the filters and the two thresholds do when part of the paper is dark
  C  artificial motion blur: how far it can go before letters stop being readable
  D  threshold block size (adaptive) against Otsu, hardest lighting
  T  what each preprocessor costs inside the whole grid detector (ms per frame)
  E  example images -> experiments/T1/results/noise_blur_examples.png

Metrics (all measured against ground truth from tools/make_synthetic.py)
  psnr      filtered gray image vs the SHARP, NOISE-FREE image with the same lighting (dB)
  ink F1    binary grid vs the true ink pixels (1.0 = perfect)
  letters   share of grid cells whose letter is read correctly by a simple template matcher (see TemplateProbe)
  specks    tiny isolated blobs (8 px or less) per grid cell in the binary image: noise that got through
            (does not depend on any reader; a contour-based reader would trip over them)
  detected  share of frames where ContourGridDetector (with that preprocessor) finds the grid with the right size
Reading uses the TRUE grid corners, so `letters` and `ink F1` isolate the pre-processing; `detected` uses the
whole detector. TemplateProbe is NOT the T3 reader: it knows the font, so absolute numbers are optimistic and
only the comparison between rows means something.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import cv2
import numpy as np
from ar_wordsearch.contracts import CELL
from ar_wordsearch.grid.detector import ContourGridDetector
from ar_wordsearch.grid.geometry import align_corners, homography
from ar_wordsearch.video.preprocess import ConfigurablePreprocessor, binarize, denoise
from tools.degrade import LIGHTING, gaussian_noise, motion_blur, psnr, salt_pepper, uneven_light
from tools.make_synthetic import ALPHA, sample

RESULTS = Path("experiments/T1/results")

# name -> arguments of denoise()
FILTERS = {
    "none": dict(kind="none"),
    "gaussian 3x3": dict(kind="gaussian", ksize=3),
    "gaussian 5x5": dict(kind="gaussian", ksize=5),
    "gaussian 7x7": dict(kind="gaussian", ksize=7),
    "median 3x3": dict(kind="median", ksize=3),
    "median 5x5": dict(kind="median", ksize=5),
    "median 7x7": dict(kind="median", ksize=7),
    "bilateral d5": dict(kind="bilateral", ksize=5, sigma_color=50, sigma_space=50),
    "bilateral d9": dict(kind="bilateral", ksize=9, sigma_color=75, sigma_space=75),
}
MAIN = ["none", "gaussian 3x3", "gaussian 5x5", "median 3x3", "median 5x5", "bilateral d5", "bilateral d9"]   # parts N, B, C, T
THRESHOLDS = ("otsu", "adaptive")
NOISES = {"gauss s=10": ("gauss", 10), "gauss s=25": ("gauss", 25), "salt&pepper 3%": ("sp", 0.03)}
SIZES = {"640x480": (640, 480), "960x540": (960, 540), "1280x720": (1280, 720)}
SENSOR_SIGMA = 5            # mild camera noise present in parts B and C
READ_NOISES = {"none": None, "gauss s=10": ("gauss", 10), "gauss s=25": ("gauss", 25),
               "gauss s=50": ("gauss", 50), "salt&pepper 3%": ("sp", 0.03), "salt&pepper 10%": ("sp", 0.10)}


def make_preprocessor(filter_name, threshold):
    return ConfigurablePreprocessor(denoise=FILTERS[filter_name]["kind"], ksize=FILTERS[filter_name].get("ksize", 3),
                                    threshold=threshold, sigma_color=FILTERS[filter_name].get("sigma_color", 50),
                                    sigma_space=FILTERS[filter_name].get("sigma_space", 50))


def gray_of(bgr):
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)


# ---------------------------------------------------------------- test cases
class Case:
    """One synthetic frame under one set of degradations, plus everything needed to score it."""

    def __init__(self, seed, light="none", blur=(0, 0), noise=None, angle=None):
        scene = {} if angle is None else dict(angle=angle)                # None: random rotation like the other tests
        sharp, self.truth = sample(seed, noise=0.0, shade=0.0, **scene)   # geometry is independent of noise/shade
        self.rows, self.cols = self.truth["rows"], self.truth["cols"]
        self.corners = np.float32(self.truth["corners"])
        H, _ = homography(self.corners, self.cols * CELL, self.rows * CELL)
        self.truth_ink = cv2.warpPerspective(gray_of(sharp), H, (self.cols * CELL, self.rows * CELL)) < 128
        lit = uneven_light(sharp, light)
        self.clean = gray_of(lit)                                         # sharp, noise-free, same lighting
        frame = motion_blur(lit, *blur)
        if noise is not None:
            kind, level = noise
            frame = gaussian_noise(frame, level, seed) if kind == "gauss" else salt_pepper(frame, level, seed)
        self.frame, self.gray = frame, gray_of(frame)
        self.H = H

    def warp(self, gray):
        return cv2.warpPerspective(gray, self.H, (self.cols * CELL, self.rows * CELL))


# ---------------------------------------------------------------- a simple letter reader (measuring stick)
class TemplateProbe:
    """Normalised correlation of each cell with A..Z rendered in the generator's font; +-4 px shift allowed.
    Works at half resolution (32 px cells) to stay fast."""
    HALF = CELL // 2
    MARGIN, SHIFT, MIN_SCORE = 4, 2, 0.3

    def __init__(self):
        scale = 1.2 * CELL / 60
        tpl = []
        for ch in ALPHA:
            canvas = np.full((CELL, CELL), 250, np.uint8)
            (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_DUPLEX, scale, 2)
            cv2.putText(canvas, ch, ((CELL - tw) // 2, (CELL + th) // 2), cv2.FONT_HERSHEY_DUPLEX, scale, 15, 2,
                        cv2.LINE_AA)
            small = self._prepare((canvas < 128).astype(np.uint8) * 255)
            tpl.append(small[self.MARGIN:-self.MARGIN, self.MARGIN:-self.MARGIN].ravel())
        self.templates = self._normalise(np.array(tpl, np.float32))

    @staticmethod
    def _prepare(binary):
        h, w = binary.shape
        small = cv2.resize(binary, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small, (3, 3), 0.8).astype(np.float32) / 255

    @staticmethod
    def _normalise(rows):
        rows = rows - rows.mean(axis=1, keepdims=True)
        return rows / (np.linalg.norm(rows, axis=1, keepdims=True) + 1e-6)

    def read(self, binary, rows, cols):
        """binary: ink = 255, shape (rows*CELL, cols*CELL). Returns a list of rows x cols strings ('' = unreadable)."""
        grid, half = self._prepare(binary), self.HALF
        cells = grid.reshape(rows, half, cols, half).transpose(0, 2, 1, 3).reshape(rows * cols, half, half)
        m, s = self.MARGIN, self.SHIFT
        best, best_index = np.full(len(cells), -1.0, np.float32), np.zeros(len(cells), int)
        for dy in range(-s, s + 1):
            for dx in range(-s, s + 1):
                patch = cells[:, m + dy:half - m + dy, m + dx:half - m + dx].reshape(len(cells), -1)
                scores = self._normalise(patch) @ self.templates.T
                index = scores.argmax(axis=1)
                top = scores[np.arange(len(cells)), index]
                better = top > best
                best[better], best_index[better] = top[better], index[better]
        letters = [ALPHA[i] if b >= self.MIN_SCORE else "" for i, b in zip(best_index, best)]
        return [letters[r * cols:(r + 1) * cols] for r in range(rows)]


PROBE = TemplateProbe()


# ---------------------------------------------------------------- scoring
def ink_f1(binary, truth):
    pred = binary > 0
    tp = np.count_nonzero(pred & truth)
    return 2 * tp / max(1, np.count_nonzero(pred) + np.count_nonzero(truth))


def specks_per_cell(binary, case):
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    return int(np.count_nonzero(stats[1:, cv2.CC_STAT_AREA] <= 8)) / (case.rows * case.cols)


def letter_accuracy(binary, case):
    got = PROBE.read(binary, case.rows, case.cols)
    hits = sum(g == t for gr, tr in zip(got, case.truth["letters"]) for g, t in zip(gr, tr))
    return hits / (case.rows * case.cols)


def score_reading(case, filter_name, threshold, block=None):
    """Filter and threshold the warped grid (what T3 will do with det.warped), then score it."""
    smooth = denoise(case.warp(case.gray), **FILTERS[filter_name])
    binary = binarize(smooth, threshold, block)
    return ink_f1(binary, case.truth_ink), letter_accuracy(binary, case), specks_per_cell(binary, case)


def score_detection(case, filter_name, threshold):
    det = ContourGridDetector(make_preprocessor(filter_name, threshold)).detect(case.frame)
    if det is None:
        return 0.0, None
    ok = sorted((det.rows, det.cols)) == sorted((case.rows, case.cols))
    err = float(np.linalg.norm(align_corners(det.corners, case.corners) - case.corners, axis=1).mean())
    return float(ok), err


def median(values):
    return float(np.median(values)) if len(values) else None


def timed(fn, repeat=25):
    fn()
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return 1000 * float(np.median(times))


def table(title, header, rows):
    widths = [max(len(str(x)) for x in col) for col in zip(header, *rows)]
    line = lambda r: "| " + " | ".join(str(x).rjust(w) if i else str(x).ljust(w)
                                       for i, (x, w) in enumerate(zip(r, widths))) + " |"
    print(f"\n{title}")
    print(line(header))
    print("|" + "|".join("-" * (w + 2) for w in widths) + "|")
    for r in rows:
        print(line(r))


def fmt(x, digits=2):
    return "-" if x is None else f"{x:.{digits}f}"


# ---------------------------------------------------------------- part A: filters alone
def part_a(n):
    cases = {name: [Case(seed, noise=spec) for seed in range(n)] for name, spec in NOISES.items()}
    sharp = [Case(seed) for seed in range(n)]
    result = {}
    base = {name: float(np.mean([psnr(c.gray, c.clean) for c in cs])) for name, cs in cases.items()}
    rows = [["no filter (noisy image)", "-", "-", "-"] + [fmt(base[k], 1) for k in NOISES] + ["99.0"]]
    frame = cases["gauss s=25"][0].gray
    for name, args in FILTERS.items():
        if name == "none":
            continue
        times = {label: timed(lambda g=cv2.resize(frame, size): denoise(g, **args))
                 for label, size in SIZES.items()}
        scores = {k: float(np.mean([psnr(denoise(c.gray, **args), c.clean) for c in cs])) for k, cs in cases.items()}
        self_damage = float(np.mean([psnr(denoise(c.clean, **args), c.clean) for c in sharp]))
        result[name] = dict(ms=times, psnr=scores, psnr_on_clean=self_damage)
        rows.append([name] + [fmt(times[k], 1) for k in SIZES] + [fmt(scores[k], 1) for k in NOISES] +
                    [fmt(self_damage, 1)])
    table(f"A. Filters alone, {n} frames of 1280x720. Time = median ms per call; PSNR in dB",
          ["filter"] + [f"ms {k}" for k in SIZES] + [f"PSNR {k}" for k in NOISES] + ["PSNR on clean"], rows)
    print("   'PSNR on clean' = the filter applied to a NOISE-FREE image: how much sharp detail it destroys.")
    thr_rows, thr = [], {}
    for method in THRESHOLDS:
        t = {label: timed(lambda g=cv2.resize(frame, size): binarize(g, method)) for label, size in SIZES.items()}
        thr[method] = t
        thr_rows.append([method] + [fmt(t[k], 2) for k in SIZES])
    table("A2. Threshold alone, median ms per call", ["threshold"] + list(SIZES), thr_rows)
    return dict(noise_baseline_psnr=base, filters=result, thresholds_ms=thr)


# ---------------------------------------------------------------- parts B and C
def evaluate(cases, detect=True):
    """For every (filter, threshold) in MAIN x THRESHOLDS: mean ink F1, mean letter accuracy, detection."""
    out = {}
    for f in MAIN:
        smooth_psnr = float(np.mean([psnr(denoise(c.gray, **FILTERS[f]), c.clean) for c in cases]))
        for t in THRESHOLDS:
            f1s, accs, specks, found, errs = [], [], [], [], []
            for c in cases:
                f1, acc, sp = score_reading(c, f, t)
                f1s.append(f1)
                accs.append(acc)
                specks.append(sp)
                if detect:
                    ok, err = score_detection(c, f, t)
                    found.append(ok)
                    if err is not None:
                        errs.append(err)
            out[(f, t)] = dict(psnr=smooth_psnr, ink_f1=float(np.mean(f1s)), letters=float(np.mean(accs)),
                               specks=float(np.mean(specks)), detected=float(np.mean(found)) if detect else None, corner_px=median(errs))
    return out


def part_n(n, detect):
    result = {}
    for name, spec in READ_NOISES.items():
        cases = [Case(seed, noise=spec) for seed in range(n)]
        result[name] = evaluate(cases, detect)
    show(result, "N. Noise (no lighting problem, no blur)", "noise")
    return jsonable(result)


def part_b(n, detect):
    result = {}
    for light in LIGHTING:
        cases = [Case(seed, light=light, noise=("gauss", SENSOR_SIGMA)) for seed in range(n)]
        result[light] = evaluate(cases, detect)
    show(result, "B. Lighting (sensor noise sigma=5)", "lighting")
    return jsonable(result)


def part_c(n, detect):
    scenes = {"none": (0, 0), "L=5 horiz": (5, 0), "L=9 horiz": (9, 0), "L=15 horiz": (15, 0),
              "L=9 diag 45": (9, 45), "L=15 vertical": (15, 90)}
    result = {}
    for name, blur in scenes.items():
        cases = [Case(seed, blur=blur, noise=("gauss", SENSOR_SIGMA)) for seed in range(n)]
        result[name] = evaluate(cases, detect)
    show(result, "C. Motion blur (L = blur length in px at 1280x720, sensor noise sigma=5)", "blur")
    return jsonable(result)


def show(result, title, label):
    for metric, name in (("letters", "letters read correctly (share of cells)"), ("ink_f1", "ink F1"),
                         ("specks", "specks per cell (lower is better)"),
                         ("detected", "grid detected with the right size")):
        if metric == "detected" and next(iter(next(iter(result.values())).values()))["detected"] is None:
            continue
        rows = []
        for scene, scores in result.items():
            for f in MAIN:
                rows.append([scene, f] + [fmt(scores[(f, t)][metric], 2 if metric != "specks" else 1)
                                      for t in THRESHOLDS])
        table(f"{title}: {name}", [label, "filter"] + list(THRESHOLDS), rows)
    rows = [[scene, f, fmt(scores[(f, "otsu")]["psnr"], 1)] for scene, scores in result.items() for f in MAIN]
    table(f"{title}: PSNR of the filtered image vs the sharp noise-free image (dB)", [label, "filter", "PSNR"], rows)


def jsonable(result):
    return {scene: {f"{f} + {t}": v for (f, t), v in scores.items()} for scene, scores in result.items()}


# ---------------------------------------------------------------- part D: adaptive block size
def part_d(n):
    blocks = [CELL // 2 | 1, CELL | 1, 2 * CELL | 1, None]
    result = {}
    rows = []
    for light in ("none", "shadow"):
        cases = [Case(seed, light=light, noise=("gauss", SENSOR_SIGMA)) for seed in range(n)]
        for b in blocks:
            r = [score_reading(c, "gaussian 3x3", "adaptive", b) for c in cases]
            result[f"{light} block={b or 'default'}"] = dict(ink_f1=float(np.mean([x[0] for x in r])),
                                                              letters=float(np.mean([x[1] for x in r])),
                                                              specks=float(np.mean([x[2] for x in r])))
            entry = result[f"{light} block={b or 'default'}"]
            rows.append([light, b or "default (1/20 of side)", fmt(entry["ink_f1"]), fmt(entry["letters"]),
                         fmt(entry["specks"], 1)])
        r = [score_reading(c, "gaussian 3x3", "otsu") for c in cases]
        result[f"{light} otsu"] = dict(ink_f1=float(np.mean([x[0] for x in r])), letters=float(np.mean([x[1] for x in r])),
                                       specks=float(np.mean([x[2] for x in r])))
        entry = result[f"{light} otsu"]
        rows.append([light, "otsu", fmt(entry["ink_f1"]), fmt(entry["letters"]), fmt(entry["specks"], 1)])
    table("D. Adaptive block size on the warped grid (Gaussian 3x3 first, C=10)",
          ["lighting", "threshold / block", "ink F1", "letters", "specks/cell"], rows)
    return result


# ---------------------------------------------------------------- part T: cost inside the detector
def part_t(n):
    frames = [Case(seed, noise=("gauss", SENSOR_SIGMA)).frame for seed in range(n)]
    result, rows = {}, []
    for f in MAIN:
        for t in THRESHOLDS:
            detector = ContourGridDetector(make_preprocessor(f, t))
            times = []
            for frame in frames:
                t0 = time.perf_counter()
                detector.detect(frame)
                times.append(time.perf_counter() - t0)
            result[f"{f} + {t}"] = 1000 * float(np.median(times))
            rows.append([f, t, fmt(result[f"{f} + {t}"], 1)])
    table(f"T. Median ms for one ContourGridDetector.detect() on a 1280x720 frame ({n} frames)",
          ["filter", "threshold", "ms per frame"], rows)
    return result


# ---------------------------------------------------------------- part E: pictures
def label(img, text):
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()
    cv2.rectangle(img, (0, 0), (img.shape[1], 22), (0, 0, 0), -1)
    cv2.putText(img, text, (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return img


def part_e(seed=3):
    case = Case(seed, light="shadow", noise=("gauss", 15), angle=0)      # upright, so the shadow edge is mid-picture
    top = (case.rows // 2 - 1) * CELL                                    # middle rows: the shadow edge crosses here
    crop = (slice(top, top + 3 * CELL), slice(case.cols * CELL // 2 - 2 * CELL, case.cols * CELL // 2 + 2 * CELL))
    warped = case.warp(case.gray)
    columns = []
    for f in ("none", "gaussian 5x5", "median 5x5", "bilateral d9"):
        smooth = denoise(warped, **FILTERS[f])
        tiles = [label(smooth[crop], f"{f}: gray"),
                 label(binarize(smooth, "otsu")[crop], f"{f} + Otsu"),
                 label(binarize(smooth, "adaptive")[crop], f"{f} + adaptive")]
        columns.append(np.vstack(tiles))
    montage = np.hstack(columns)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / "noise_blur_examples.png"
    cv2.imwrite(str(path), montage)
    print(f"\nE. examples written to {path}")
    return str(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=20, help="frames per scenario")
    ap.add_argument("--parts", default="ANBCDTE", help="which parts to run, e.g. AB")
    ap.add_argument("--no-detect", action="store_true", help="skip the (slow) full-detector measurement")
    ap.add_argument("--out", default=str(RESULTS / "noise_blur.json"))
    args = ap.parse_args()
    report = {}
    if "A" in args.parts:
        report["A_filters"] = part_a(args.n)
    if "N" in args.parts:
        report["N_noise_reading"] = part_n(args.n, not args.no_detect)
    if "B" in args.parts:
        report["B_lighting"] = part_b(args.n, not args.no_detect)
    if "C" in args.parts:
        report["C_motion_blur"] = part_c(args.n, not args.no_detect)
    if "D" in args.parts:
        report["D_block_size"] = part_d(args.n)
    if "T" in args.parts:
        report["T_detector_ms"] = part_t(args.n)
    if "E" in args.parts:
        report["E_examples"] = part_e()
    RESULTS.mkdir(parents=True, exist_ok=True)
    out = Path(args.out)
    previous = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    out.write_text(json.dumps({**previous, **report}, indent=2), encoding="utf-8")      # a partial run keeps the rest
    print(f"\nresults -> {args.out}")


if __name__ == "__main__":
    main()

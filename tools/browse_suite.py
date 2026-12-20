"""Step through the test images one by one and watch what the grid detector (the system) makes of each.

    python tools/browse_suite.py --source data/suite              # all groups, in order
    python tools/browse_suite.py --source data/suite/motion_blur  # one group only
    python tools/browse_suite.py --source data/suite --export out/gallery   # no window: save every view as PNG

Window: LEFT  = the image + what the system found (green = detected sheet, cyan = grid lines it inferred,
                yellow = ground truth, red dot = corner 0). RIGHT = changes with key v:
                warped grid (what the letter reader receives) -> binary (after thresholding) -> clean reference.
Top banner: group, the defect and its strength, result (detected / size / corner error / time), PSNR vs clean.

Keys:  Right or d = next image     Left or a = previous     ] = next group     [ = previous group
       v = change right panel      space = auto-play on/off     s = save this view     k = show key codes
       h = hide/show help          q or Esc = quit
"""
import argparse
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar_wordsearch.contracts import CELL                              # noqa: E402
from ar_wordsearch.grid.detector import ContourGridDetector          # noqa: E402
from ar_wordsearch.grid.geometry import align_corners                # noqa: E402
from ar_wordsearch.video.preprocess import BasicPreprocessor         # noqa: E402

WIN = "Suite browser"
IMAGES = {".png", ".jpg", ".jpeg", ".bmp"}
ORDER = ["clean", "rotation", "grid_sizes", "scale", "tilt", "gaussian_noise", "salt_pepper", "defocus_blur",
         "motion_blur", "uneven_light", "low_light", "combined"]
TITLES = dict(clean="CLEAN reference", rotation="ROTATION", grid_sizes="GRID SIZE", scale="SCALE (distance)",
              tilt="PERSPECTIVE TILT", gaussian_noise="GAUSSIAN NOISE", salt_pepper="SALT & PEPPER NOISE",
              defocus_blur="GAUSSIAN (DEFOCUS) BLUR", motion_blur="MOTION BLUR", uneven_light="UNEVEN LIGHT",
              low_light="LOW LIGHT + NOISE", combined="COMBINED defects")
VIEWS = ["warped", "binary", "clean"]
# arrow key codes differ between Windows / GTK / Qt builds of OpenCV; a/d always work. Press k to see yours.
RIGHT = {2555904, 65363, 16777236, 0x270000}
LEFT = {2424832, 65361, 16777234, 0x250000}
QUIT = {ord("q"), 27}
GREEN, RED, ORANGE, WHITE, GREY = (0, 220, 0), (60, 60, 255), (0, 165, 255), (255, 255, 255), (170, 170, 170)


# ------------------------------------------------------------------ items
def discover(source):
    src = Path(source)
    if not src.is_dir():
        sys.exit(f"error: {source!r} is not a folder")

    def images(folder):
        return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGES)

    dirs = [src] if images(src) else [p for p in src.iterdir() if p.is_dir() and p.name != "videos"]
    dirs.sort(key=lambda p: (ORDER.index(p.name) if p.name in ORDER else len(ORDER), p.name))
    items = []
    for d in dirs:
        for f in images(d):
            js = f.with_suffix(".json")
            items.append(dict(path=f, group=d.name, truth=json.loads(js.read_text()) if js.exists() else None))
    if not items:
        sys.exit(f"error: no images found in {source!r} (looking for {', '.join(sorted(IMAGES))})")
    return items


def describe(group, c):
    """Human text for the defect, from the condition saved in the JSON."""
    if not c:
        return "no condition info"
    k = c.get("kind")
    if group == "rotation":
        return f"sheet rotated {c['angle']} deg"
    if group == "grid_sizes":
        return f"{c['rows']}x{c['cols']} grid" + (" with cell lines" if c.get("cell_lines") else "")
    if group == "scale":
        return f"sheet fills {c['fill']:.0%} of the frame"
    if group == "tilt":
        return f"perspective tilt {c['tilt']}"
    if group == "clean":
        return f"base {c.get('base', '')}: no noise, no blur, even light"
    if k == "noise":
        return f"sigma = {c['sigma']} (grey levels)"
    if k == "sp":
        return f"{c['amount']:.0%} of pixels black/white"
    if k == "blur":
        return f"Gaussian blur sigma = {c['sigma']} px"
    if k == "motion":
        return f"blur length {c['length']} px, direction {c['angle']} deg"
    if k == "light":
        return f"{c['shape']} light, strength {c['strength']:.0%}"
    if k == "low":
        return f"brightness x{c['gain']}, noise sigma {c['sigma']}"
    if k == "combo":
        parts = [f"{n} {c[n]}" for n in ("strength", "blur", "motion", "sigma", "sp") if c.get(n)]
        return "light gradient + blur + motion + noise: " + ", ".join(parts)
    return ", ".join(f"{a}={b}" for a, b in c.items())


# ------------------------------------------------------------------ analysis
def analyse(detector, image, truth):
    t0 = time.perf_counter()
    det = detector.detect(image)
    ms = 1000 * (time.perf_counter() - t0)
    info = dict(det=det, ms=ms, err=None, size_ok=None)
    if det is not None and truth:
        gt = np.float32(truth["corners"])
        info["err"] = float(np.linalg.norm(align_corners(det.corners, gt) - gt, axis=1).mean())
        info["size_ok"] = sorted((det.rows, det.cols)) == sorted((truth["rows"], truth["cols"]))
    return info


def reference_of(item):
    truth = item["truth"]
    if truth and truth.get("reference"):
        ref = cv2.imread(str((item["path"].parent / truth["reference"]).resolve()))
        return ref
    return None


# ------------------------------------------------------------------ drawing
def put(img, text, org, color=WHITE, scale=0.55, thick=1):
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def fit(img, w, h):
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    small = cv2.resize(img, (max(1, int(iw * s)), max(1, int(ih * s))), interpolation=cv2.INTER_AREA)
    canvas = np.full((h, w, 3), 30, np.uint8)
    y, x = (h - small.shape[0]) // 2, (w - small.shape[1]) // 2
    canvas[y:y + small.shape[0], x:x + small.shape[1]] = small
    return canvas


def overlay(image, det, truth):
    out = image.copy()
    if truth:
        cv2.polylines(out, [np.int32(truth["corners"])], True, (0, 255, 255), 2, cv2.LINE_AA)
    if det is not None:
        pts = []
        for r in range(1, det.rows):
            pts += [(0, r * CELL), (det.cols * CELL, r * CELL)]
        for c in range(1, det.cols):
            pts += [(c * CELL, 0), (c * CELL, det.rows * CELL)]
        if pts:
            mapped = cv2.perspectiveTransform(np.float32(pts).reshape(-1, 1, 2), det.H_inv).reshape(-1, 2, 2)
            for a, b in mapped:
                cv2.line(out, (int(a[0]), int(a[1])), (int(b[0]), int(b[1])), (255, 200, 0), 1, cv2.LINE_AA)
        cv2.polylines(out, [np.int32(det.corners)], True, (0, 255, 0), 4, cv2.LINE_AA)
        cv2.circle(out, tuple(int(v) for v in det.corners[0]), 10, (0, 0, 255), -1)
    return out


def right_panel(view, image, info, ref, pre):
    det = info["det"]
    if view == "warped":
        if det is None:
            return None, "warped grid: nothing detected"
        warped = cv2.cvtColor(det.warped, cv2.COLOR_GRAY2BGR)
        for r in range(1, det.rows):
            cv2.line(warped, (0, r * CELL), (warped.shape[1], r * CELL), (255, 200, 0), 1)
        for c in range(1, det.cols):
            cv2.line(warped, (c * CELL, 0), (c * CELL, warped.shape[0]), (255, 200, 0), 1)
        return warped, "warped grid (what the letter reader receives)"
    if view == "binary":
        return cv2.cvtColor(pre.binary(pre.gray(image)), cv2.COLOR_GRAY2BGR), "binary image (ink = white)"
    if ref is None:
        return None, "clean reference: none for this image"
    return ref, "clean reference (same sheet, no defect)"


def compose(item, info, view, ref, pre, pw, index, total, help_on):
    image = cv2.imread(str(item["path"]))
    if image is None:
        raise SystemExit(f"cannot read {item['path']}")
    truth, det = item["truth"], info["det"]
    ph = int(pw * image.shape[0] / image.shape[1])
    left = fit(overlay(image, det, truth), pw, ph)
    img_r, caption = right_panel(view, image, info, ref, pre)
    right = fit(img_r, pw, ph) if img_r is not None else np.full((ph, pw, 3), 30, np.uint8)
    top, strip, foot = 88, 26, 30
    canvas = np.zeros((top + strip + ph + foot, 2 * pw, 3), np.uint8)
    canvas[top + strip:top + strip + ph, :pw], canvas[top + strip:top + strip + ph, pw:] = left, right
    put(canvas, "LEFT: green = detected | cyan = grid | yellow = truth", (10, top + 18), GREY, 0.5)
    put(canvas, "RIGHT: " + caption, (pw + 10, top + 18), GREY, 0.5)
    cond = (truth or {}).get("condition")
    group = item["group"]
    put(canvas, f"[{index + 1}/{total}]  {TITLES.get(group, group.upper())}  -  {describe(group, cond)}",
        (10, 26), (0, 255, 255), 0.72, 2)
    if det is None:
        verdict, color = "NOT DETECTED", RED
    elif info["size_ok"] is False:
        verdict, color = f"WRONG SIZE: found {det.rows}x{det.cols}", ORANGE
    else:
        verdict, color = f"DETECTED {det.rows}x{det.cols}", GREEN
    extra = f"   corner error {info['err']:.1f} px" if info["err"] is not None else ""
    truth_txt = f"   (truth {truth['rows']}x{truth['cols']})" if truth else ""
    score = f"   score {det.score:.2f}" if det is not None else ""
    put(canvas, f"{verdict}{truth_txt}{extra}{score}   time {info['ms']:.0f} ms", (10, 54), color, 0.65, 2)
    psnr = f"PSNR vs clean: {cv2.PSNR(image, ref):.1f} dB   " if ref is not None and ref.shape == image.shape else ""
    put(canvas, f"{psnr}file: {item['path'].name}", (10, 78), GREY, 0.5)
    if help_on:
        put(canvas, "Right/d next | Left/a prev | ] [ group | v right panel | space auto | s save | k keycodes | q quit",
            (10, top + strip + ph + 21), GREY, 0.5)
    return canvas


# ------------------------------------------------------------------ run
def main():
    ap = argparse.ArgumentParser(description="Step through test images and watch the detector work.")
    ap.add_argument("--source", default="data/suite", help="suite folder (all groups) or one group folder")
    ap.add_argument("--panel-width", type=int, default=640, help="width of each of the two panels (default 640)")
    ap.add_argument("--export", metavar="DIR", help="no window: save every image's composite view to DIR")
    ap.add_argument("--start", type=int, default=1, help="first image number (1-based)")
    args = ap.parse_args()

    items = discover(args.source)
    detector, pre = ContourGridDetector(BasicPreprocessor()), BasicPreprocessor()
    cache = {}

    def info_of(i):
        if i not in cache:
            image = cv2.imread(str(items[i]["path"]))
            cache[i] = analyse(detector, image, items[i]["truth"])
        return cache[i]

    def draw(i, view, help_on=True):
        return compose(items[i], info_of(i), VIEWS[view], reference_of(items[i]), pre, args.panel_width,
                       i, len(items), help_on)

    if args.export:
        out = Path(args.export)
        out.mkdir(parents=True, exist_ok=True)
        for i, item in enumerate(items):
            cv2.imwrite(str(out / f"{i + 1:03d}_{item['group']}_{item['path'].stem}.png"), draw(i, 0, False))
        found = sum(info_of(i)["det"] is not None for i in range(len(items)))
        print(f"saved {len(items)} views to {out}   (grid detected in {found}/{len(items)})")
        return

    groups = [it["group"] for it in items]

    def jump_group(i, step):
        starts = [k for k in range(len(items)) if k == 0 or groups[k] != groups[k - 1]]
        cur = max(k for k in starts if k <= i)
        pos = starts.index(cur)
        if step > 0:
            return starts[min(pos + 1, len(starts) - 1)]
        return starts[pos - 1] if i == cur and pos > 0 else cur

    cv2.namedWindow(WIN, cv2.WINDOW_NORMAL)
    i, view, auto, help_on, show_keys = min(max(args.start, 1), len(items)) - 1, 0, False, True, False
    dirty, last = True, time.time()
    print(__doc__.split("Keys:")[1].strip())
    while True:
        if dirty:
            cv2.imshow(WIN, draw(i, view, help_on))
            dirty = False
        key = cv2.waitKeyEx(50)
        try:
            if cv2.getWindowProperty(WIN, cv2.WND_PROP_VISIBLE) < 1:
                break
        except cv2.error:
            break
        if auto and time.time() - last > 1.0:
            i, dirty, last = (i + 1) % len(items), True, time.time()
        if key == -1:
            continue
        if show_keys:
            print("key code:", key)
        if key in QUIT:
            break
        elif key in RIGHT or key == ord("d"):
            i, dirty = min(i + 1, len(items) - 1), True
        elif key in LEFT or key == ord("a"):
            i, dirty = max(i - 1, 0), True
        elif key == ord("]"):
            i, dirty = jump_group(i, +1), True
        elif key == ord("["):
            i, dirty = jump_group(i, -1), True
        elif key == ord("v"):
            view, dirty = (view + 1) % len(VIEWS), True
        elif key == ord(" "):
            auto, last = not auto, time.time()
        elif key == ord("h"):
            help_on, dirty = not help_on, True
        elif key == ord("k"):
            show_keys = not show_keys
            print("key codes on" if show_keys else "key codes off")
        elif key == ord("s"):
            folder = Path("snapshots")
            folder.mkdir(exist_ok=True)
            path = folder / f"view_{i + 1:03d}_{items[i]['group']}_{items[i]['path'].stem}.png"
            cv2.imwrite(str(path), draw(i, view, False))
            print("saved", path)
        last = time.time() if key != -1 else last
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

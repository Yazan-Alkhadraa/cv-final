"""Check that the system really reads the data made by tools/make_test_suite.py.

    python tools/check_suite.py --suite data/suite
    python tools/check_suite.py --suite data/suite --groups rotation gaussian_noise

Level 1  SOURCE : VideoSource returns every image bit-exact and every video frame (count and size).
Level 2  GRID   : the grid detector finds the sheet; compares rows/cols and corners with the ground truth.
Level 3  LETTERS: reported as a note only (the letter reader is T3a; while it is a stub no letter is read).
"""
import argparse
import json
import sys
from pathlib import Path
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar_wordsearch.grid.detector import ContourGridDetector          # noqa: E402
from ar_wordsearch.grid.geometry import align_corners                # noqa: E402
from ar_wordsearch.video.preprocess import BasicPreprocessor         # noqa: E402
from ar_wordsearch.video.source import VideoSource                   # noqa: E402
import time                                                          # noqa: E402


def grid_stats(detector, items):
    """items: (image, truth_corners, rows, cols). Returns detected, size_ok, corner error, time (medians)."""
    found = sized = 0
    errors, times = [], []
    for image, gt, rows, cols in items:
        t0 = time.perf_counter()
        det = detector.detect(image)
        times.append(time.perf_counter() - t0)
        if det is None:
            continue
        found += 1
        gt = np.float32(gt)
        errors.append(float(np.linalg.norm(align_corners(det.corners, gt) - gt, axis=1).mean()))
        sized += sorted((det.rows, det.cols)) == sorted((rows, cols))
    n = max(1, len(items))
    return found / n, sized / n, (float(np.median(errors)) if errors else None), 1000 * float(np.median(times))


def check_folder(folder, detector):
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() == ".png")
    exact, items = 0, []
    with VideoSource(str(folder)) as src:
        for path, frame in zip(files, src):
            exact += np.array_equal(frame.image, cv2.imread(str(path)))
            truth = json.loads(path.with_suffix(".json").read_text())
            items.append((frame.image, truth["corners"], truth["rows"], truth["cols"]))
        extra = sum(1 for _ in src)                          # must be 0: nothing left after len(files)
    return len(files), exact == len(files) and extra == 0, grid_stats(detector, items)


def check_video(path, detector, every=10):
    truth = json.loads(path.with_suffix(".json").read_text())
    n, items, size = 0, [], None
    with VideoSource(str(path)) as src:
        for frame in src:
            size = frame.image.shape[1::-1]
            if n % every == 0:
                items.append((frame.image, truth["corners_per_frame"][n], truth["rows"], truth["cols"]))
            n += 1
    ok = n == truth["frames"] and size == (1280, 720)
    return n, ok, grid_stats(detector, items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", default="data/suite")
    ap.add_argument("--groups", nargs="+", help="folders to check (default all, plus videos)")
    args = ap.parse_args()
    root = Path(args.suite)
    detector = ContourGridDetector(BasicPreprocessor())
    folders = [p for p in sorted(root.iterdir()) if p.is_dir() and p.name != "videos"]
    if args.groups:
        folders = [p for p in folders if p.name in args.groups]
    print(f"{'source':26s}{'files':>6s}{'read ok':>9s}{'grid found':>12s}{'size ok':>9s}{'err px':>8s}{'ms':>7s}")
    bad = 0
    rows = [(p.name, *check_folder(p, detector)) for p in folders]
    if (root / "videos").is_dir() and not args.groups:
        rows += [(f"videos/{p.name}", *check_video(p, detector)) for p in sorted((root / "videos").glob("*.mp4"))]
    for name, n, ok, (found, sized, err, ms) in rows:
        bad += not ok
        print(f"{name:26s}{n:6d}{'YES' if ok else 'NO':>9s}{found:12.0%}{sized:9.0%}"
              f"{(f'{err:.2f}' if err is not None else '-'):>8s}{ms:7.1f}")
    print("\nread ok = every image identical to the file on disk / every video frame delivered.")
    print("grid found / size ok / err px = detector vs ground truth (video: every 10th frame).")
    print("letters: not checked here; the reader (T3a) is a separate task.")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

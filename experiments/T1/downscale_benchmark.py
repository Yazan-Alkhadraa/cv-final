"""T1 point 1, task 8: how much time does detecting on a downscaled copy save, and what does it cost?

    python -m experiments.T1.downscale_benchmark --n 40
"""
import argparse
import json
import time
import numpy as np
from ar_wordsearch.grid.detector import ContourGridDetector
from ar_wordsearch.grid.geometry import align_corners
from ar_wordsearch.video.preprocess import BasicPreprocessor
from tools.make_synthetic import sample


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--out", default="experiments/T1/results/downscale.json")
    args = ap.parse_args()
    cases = [sample(seed, fill=0.7) for seed in range(args.n)]         # grids of medium size in the frame
    report = {}
    print(f"{'long side':>10s} {'detected':>9s} {'size ok':>8s} {'corner err px':>14s} {'median ms':>10s}")
    for side in (1280, 960, 640, 480):
        det = ContourGridDetector(BasicPreprocessor(), max_side=side)
        ok = sized = 0
        errors, times = [], []
        for frame, truth in cases:
            t0 = time.perf_counter()
            found = det.detect(frame)
            times.append(time.perf_counter() - t0)
            if found is None:
                continue
            ok += 1
            gt = np.float32(truth["corners"])
            errors.append(float(np.linalg.norm(align_corners(found.corners, gt) - gt, axis=1).mean()))
            sized += sorted((found.rows, found.cols)) == sorted((truth["rows"], truth["cols"]))
        row = dict(detected=ok / args.n, size_correct=sized / args.n,
                   corner_error_px=round(float(np.median(errors)), 2) if errors else None,
                   median_ms=round(1000 * float(np.median(times)), 1))
        report[str(side)] = row
        print(f"{side:>10d} {row['detected']:>9.2f} {row['size_correct']:>8.2f} {str(row['corner_error_px']):>14s} {row['median_ms']:>10.1f}")
    with open(args.out, "w") as fh:
        json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()

"""T2 evaluation on synthetic frames: detection rate, size accuracy, corner error, time.
python -m experiments.T2.evaluate --n 200
"""

import argparse
import json
import time
import cv2
import numpy as np
from ar_wordsearch.grid.detector import ContourGridDetector
from ar_wordsearch.grid.geometry import align_corners
from ar_wordsearch.video.preprocess import BasicPreprocessor
from tools.make_synthetic import sample

SCENARIOS = {
    "clean": dict(noise=1.0, shade=0.05, tilt=0.03),
    "tilted": dict(tilt=0.10),
    "noisy_shaded": dict(noise=10.0, shade=0.55),
    "cell_lines": dict(cell_lines=True),
    "motion_blur": dict(blur=7),
}


def run(n):
    detector = ContourGridDetector(BasicPreprocessor())
    report = {}
    for name, options in SCENARIOS.items():
        options = dict(options)
        blur = options.pop("blur", 0)
        found, sized, errors, times = 0, 0, [], []
        for seed in range(n):
            frame, truth = sample(seed, **options)
            if blur:
                frame = cv2.filter2D(
                    frame, -1, np.full((1, blur), 1 / blur, np.float32)
                )
            start = time.perf_counter()
            det = detector.detect(frame)
            times.append(time.perf_counter() - start)
            if det is None:
                continue
            found += 1
            gt = np.float32(truth["corners"])
            aligned = align_corners(det.corners, gt)
            errors.append(float(np.linalg.norm(aligned - gt, axis=1).mean()))
            sized += sorted((det.rows, det.cols)) == sorted(
                (truth["rows"], truth["cols"])
            )
        report[name] = dict(
            frames=n,
            detected=found / n,
            size_correct=sized / n,
            corner_error_px_median=(
                round(float(np.median(errors)), 2) if errors else None
            ),
            time_ms_median=round(1000 * float(np.median(times)), 1),
        )
    return report


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=100)
    result = run(ap.parse_args().n)
    print(json.dumps(result, indent=2))
    with open("experiments/T2/results_synthetic.json", "w") as fh:
        json.dump(result, fh, indent=2)

#!/usr/bin/env python3
"""Live camera test for the existing ar_wordsearch T1 preprocessing pipeline.

Run from the repository root:
    python -u tools/live_preprocessing_test.py --camera 0 --backend v4l2

Keys:
    q / ESC : quit
    s       : save the current camera frame and 2x2 diagnostic panel
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
import sys
sys.path.insert(0, str(ROOT))

from ar_wordsearch.video.preprocess import BasicPreprocessor
from ar_wordsearch.grid.detector import ContourGridDetector


def as_bgr(image: np.ndarray) -> np.ndarray:
    if image.ndim == 2:
        return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    return image.copy()


def fit_panel(image: np.ndarray, size: tuple[int, int], title: str) -> np.ndarray:
    width, height = size
    image = as_bgr(image)
    h, w = image.shape[:2]
    scale = min(width / w, height / h)
    nw, nh = max(1, int(w * scale)), max(1, int(h * scale))
    resized = cv2.resize(image, (nw, nh), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((height + 30, width, 3), dtype=np.uint8)
    x, y = (width - nw) // 2, 30 + (height - nh) // 2
    canvas[y:y + nh, x:x + nw] = resized
    cv2.putText(canvas, title, (8, 21), cv2.FONT_HERSHEY_SIMPLEX,
                0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return canvas


def open_capture(index: int, backend: str, width: int, height: int, url=None):
    if url:
        cap = cv2.VideoCapture(url)
    elif backend == "v4l2":
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
    elif backend == "any":
        cap = cv2.VideoCapture(index)
    else:
        raise ValueError("backend must be 'v4l2' or 'any'")

    if not cap.isOpened():
        cap.release()
        target = url if url else f"camera index {index} ({backend})"
        raise RuntimeError(f"Could not open video source: {target}")

    if not url:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)

    return cap


def main():
    parser = argparse.ArgumentParser(description="Live T1 preprocessing and grid-detection test")
    parser.add_argument("--camera", type=int, default=0, help="local camera index")
    parser.add_argument("--url", help="HTTP video stream URL, e.g. http://172.21.112.1:8080/video")
    parser.add_argument("--backend", choices=("v4l2", "any"), default="v4l2")
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--detect-every", type=int, default=3,
                        help="run grid detection every N frames (default: 3)")
    parser.add_argument("--out", default="outputs/live_test")
    args = parser.parse_args()

    print("[1/4] Initializing preprocessing...", flush=True)
    pre = BasicPreprocessor()
    detector = ContourGridDetector(pre)
    print(f"      Preprocessor: {pre.describe()}", flush=True)

    if args.url:
        print(f"[2/4] Opening video stream: {args.url}...", flush=True)
    else:
        print(f"[2/4] Opening camera {args.camera} ({args.backend})...", flush=True)

    cap = open_capture(
        args.camera, args.backend, args.width, args.height, url=args.url
    )
    actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"      Camera opened: {actual_w}x{actual_h}", flush=True)

    print("[3/4] Starting live processing. Press q to quit, s to save.", flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)

    frame_no = 0
    last_time = time.perf_counter()
    fps_ema = 0.0
    last_detection = None
    last_detection_ms = 0.0
    last_panels = None
    paused = False
    try:
        while True:
            if paused:
                if last_panels is not None:
                    paused_panel = last_panels.copy()
                    cv2.putText(
                        paused_panel, "PAUSED - Press P to resume",
                        (20, 65), cv2.FONT_HERSHEY_SIMPLEX,
                        1.0, (0, 0, 255), 2, cv2.LINE_AA
                    )
                    cv2.imshow(
                        "Arabic Word Search - Live T1 Test",
                        paused_panel
                    )

                key = cv2.waitKey(30) & 0xFF

                if key in (ord("q"), 27):
                    break
                elif key == ord("p"):
                    paused = False

                continue
            ok, frame = cap.read()
            if not ok or frame is None:
                print("Camera read failed; stopping.", flush=True)
                break

            t0 = time.perf_counter()
            gray = pre.gray(frame)
            smooth = pre.smooth(gray)
            binary = pre.binary(gray)
            preprocess_ms = (time.perf_counter() - t0) * 1000.0

            detection_text = "Grid: not checked yet"
            if frame_no % max(1, args.detect_every) == 0:
                td = time.perf_counter()
                last_detection = detector.detect(frame)
                last_detection_ms = (time.perf_counter() - td) * 1000.0

            warped = None
            warped_smooth = None
            warped_binary = None
            warped_preprocess_ms = 0.0

            if last_detection is not None:
                warped = last_detection.warped

                # Apply the same preprocessing pipeline to the corrected grid.
                tw = time.perf_counter()
                warped_smooth = pre.smooth(warped)
                warped_binary = pre.binary(warped)
                warped_preprocess_ms = (time.perf_counter() - tw) * 1000.0

                detection_text = (
                    f"Grid: {last_detection.rows}x{last_detection.cols} "
                    f"| score={last_detection.score:.3f} "
                    f"| detect={last_detection_ms:.1f}ms"
                )
            else:
                detection_text = f"Grid: not found | detect={last_detection_ms:.1f}ms"

            now = time.perf_counter()
            instant_fps = 1.0 / max(now - last_time, 1e-9)
            last_time = now
            fps_ema = instant_fps if fps_ema == 0 else 0.85 * fps_ema + 0.15 * instant_fps

            empty_grid = np.zeros_like(gray)

            p1 = fit_panel(frame, (420, 236), "1. Camera")
            p2 = fit_panel(smooth, (420, 236), "2. Full-frame Gaussian")
            p3 = fit_panel(binary, (420, 236), "3. Full-frame Adaptive Binary")

            p4 = fit_panel(
                warped if warped is not None else empty_grid,
                (420, 236), "4. Warped Grid"
            )
            p5 = fit_panel(
                warped_smooth if warped_smooth is not None else empty_grid,
                (420, 236), "5. Warped Gaussian"
            )
            p6 = fit_panel(
                warped_binary if warped_binary is not None else empty_grid,
                (420, 236), "6. Warped Adaptive Binary"
            )

            top = np.hstack((p1, p2, p3))
            bottom = np.hstack((p4, p5, p6))
            panel = np.vstack((top, bottom))

            status = (
                f"Preprocess: {preprocess_ms:.1f} ms | "
                f"FPS: {fps_ema:.1f} | {detection_text}"
            )
            display_panel = np.zeros(
                (panel.shape[0] + 30, panel.shape[1], 3),
                dtype=np.uint8
            )
            display_panel[30:, :] = panel

            cv2.rectangle(
                display_panel,
                (0, 0),
                (display_panel.shape[1], 29),
                (35, 35, 35),
                -1
            )
            cv2.putText(
                display_panel, status, (10, 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52, (0, 255, 255), 1, cv2.LINE_AA
            )

            cv2.imshow("Arabic Word Search - Live T1 Test", display_panel)
            last_panels = display_panel
            frame_no += 1

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("s"):
                stamp = time.strftime("%Y%m%d_%H%M%S")
                raw_path = Path(args.out) / f"frame_{stamp}.jpg"
                panel_path = Path(args.out) / f"diagnostics_{stamp}.jpg"
                cv2.imwrite(str(raw_path), frame)
                cv2.imwrite(str(panel_path), panel)
                print(f"Saved: {raw_path} and {panel_path}", flush=True)
                
            if key == ord("p"):
                paused = True

    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"[4/4] Finished. Processed {frame_no} frames.", flush=True)
    if frame_no:
        print(f"      Last preprocessing time: {preprocess_ms:.1f} ms", flush=True)
        print(f"      Approx. displayed FPS: {fps_ema:.1f}", flush=True)
    print(f"      Saved captures directory: {args.out}", flush=True)


if __name__ == "__main__":
    main()

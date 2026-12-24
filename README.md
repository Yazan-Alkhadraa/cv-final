# Real-Time AR Word Search Solver

Classical computer vision only (Python, OpenCV, NumPy). No ML, no OCR engine, no pre-trained models.

## Run on Windows

From the project root in PowerShell:

```powershell
python -m src --source 0 --words data/examples/live_camera_words.txt --debug
```

The camera path defaults to 640x480, DirectShow (`dshow`), MJPG and latest-frame background capture on Windows. The processing loop always uses the newest available camera frame; frames captured while processing is busy are skipped rather than queued, so the preview does not replay stale frames.

For a different camera index:

```powershell
python -m src --source 1 --words data/examples/live_camera_words.txt --debug
```

For a saved video:

```powershell
python -m src --source outputs/preprocessing_real/camera_test.mp4 --words data/examples/live_camera_words.txt --debug
```

Camera options:

- `--backend auto|dshow|msmf|v4l2`
- `--size 640x480` (or another `WIDTHxHEIGHT`)
- `--fourcc MJPG` (`--fourcc none` skips codec selection)
- `--fps 30`
- `--buffer-size 1`
- `--threaded` / `--no-threaded` (background latest-frame capture is enabled by default for camera indexes)
- `--mirror`

Check what a camera actually delivers before tuning it:

```powershell
python tools/probe_camera.py --index 0 --size 640x480 --backends dshow --fourccs MJPG --threaded --work-ms 30
```

A phone camera can be used as a normal virtual webcam (for example `--source 1`).

## Controls

- `q` or `Esc`: quit
- `p` or `Space`: pause/resume processing (camera capture continues in the background)
- `s`: save a raw frame and JSON metadata under `snapshots/`
- `l`: label the next snapshot
- `h`: show/hide the timing HUD
- `r`: reset detection, tracking and recognition

The HUD shows the end-to-end FPS, per-stage timing, camera capture rate, dropped frames and the most recent asynchronous OCR duration. On exit, `timing.json` contains median FPS, per-stage medians and stall details.

## Pre-processing options

```powershell
python -m src --source 0 --words data/examples/live_camera_words.txt --denoise none --ksize 3 --threshold adaptive
```

Supported denoising methods: `none|gaussian|median|bilateral`. Threshold methods: `adaptive|otsu`. The perspective-corrected reader preserves the camera frame's grayscale polarity and applies Otsu thresholding per cell; it does not invert the entire page based on its median brightness.

## Regression sources

- `data/examples/live_reference/reference_print.png` with `data/examples/words.txt`
- `outputs/preprocessing_real/camera_test.mp4` with `data/examples/live_camera_words.txt`

Replay a video without a camera:

```powershell
python -m src --source outputs/preprocessing_real/camera_test.mp4 --words data/examples/live_camera_words.txt --debug
```

## Implementation notes

- Camera capture runs on a background `LatestFrameGrabber` thread and exposes only the newest frame.
- Grid detection and grid recognition/word search run on dedicated workers; the display/tracking loop continues while either heavy operation is in progress. The detection homography is propagated toward the latest frame with optical flow before it is used for tracking or rendering.
- Grid OCR is cached/vectorized: template features are prepared once and all cell/template correlations are evaluated in batches.
- Tracking uses the five states `SEARCH`, `LOCK`, `READ`, `TRACK` and `LOST`. OCR starts after a candidate grid is locked; ordinary tracking frames do not trigger a full reread. If the first OCR result is incomplete (for example, the camera is still focusing), at most two later retries are allowed after 45 frames each; retries stop when all listed words are found.
- A new sheet is reread only after repeated detections disagree with the current reference. If a sheet is initially out of focus and OCR returns incomplete matches, the controller can retry on later detections after 45 frames, with at most three total reads. It does not reread on every frame; a missing word match cannot trigger an unbounded loop.

## Tests

Run the automated tests from the project root:

```powershell
python -m pytest -q
```

The suite includes real-camera-frame recognition, word-search regression, background recognition responsiveness and latest-frame capture tests.

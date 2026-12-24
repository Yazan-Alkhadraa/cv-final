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

The HUD shows the end-to-end FPS, per-stage timing, camera capture rate, dropped frames and the most recent asynchronous OCR/grid-detection duration. The status/word panel and the HUD each render in their own strip below the camera frame, so neither overlays camera pixels or each other. On exit, `timing.json` contains median FPS, per-stage medians and stall details.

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
- Tracking uses the five states `SEARCH`, `LOCK`, `READ`, `TRACK` and `LOST`. OCR starts after a candidate grid is locked; ordinary tracking frames do not trigger a full reread. READ caps at `MAX_READ_ATTEMPTS = 1` OCR attempt, but never exits before `min_voting_frames` samples are available (effective cap `max(MAX_READ_ATTEMPTS, min_voting_frames)`); temporal voting requires `min_voting_frames = 1` sample (window size 5) before publishing partial results, so the system does not burn the maximum number of read iterations. In TRACK, periodic OCR samples update results only when the matrix signature changes; lower-ranked or substantially lower-quality OCR matrices cannot replace the last good word overlay. A missing word never stops processing: every publish searches all listed words and reports `NOT_FOUND` for missing ones.
- A new sheet is reread only after repeated cell disagreements with the current reference (`PaperDetector`). Ordinary frames do not reread, and a missing word match cannot trigger an unbounded loop.
- Optical flow tracking uses forward-backward consistency, RANSAC homography, feature replenishment and guarded sub-pixel corner refinement (`cornerSubPix`, 5-px window, 4-px max shift) on every tracked frame. A tracking hiccup within `TRACKING_FAILURE_GRACE_FRAMES = 3` retains the last valid pose, state, OCR votes and pending read; only sustained tracking loss moves to `LOST` and clears the paper state.
- During all post-detection states (`LOCK`, `READ`, `TRACK`), a lightweight asynchronous full-frame grid detection runs every 0.5 seconds (`TRACK_REANCHOR_INTERVAL_SECONDS = 0.5`) — including on blurry frames, tracking hiccups and occlusion. When it completes with the same rows/cols as the current grid, the detected corners are compared with the tracked corners: shifts below `0.75 px` are ignored, shifts above `80 px` are rejected, and accepted corrections are blended smoothly into the current pose with `alpha = 0.5` (`TRACK_REANCHOR_ALPHA`) without resetting the state machine, OCR votes or word results. `SEARCH` keeps its own continuous detection until a grid is acquired. Re-detection is never gated by occlusion, so a drifted pose can be corrected and false occlusion cleared after a hand passes.
- The last detected grid (row/col count, OCR letter matrix, matches, signature, quality and match rank) is remembered across tracking loss. When a re-detected grid has the same dimensions and differs in at most `REMEMBERED_GRID_MAX_DIFF` (15%) of its letters, the stored word results are reused instead of re-searching; a genuinely different grid replaces the saved state. `reset()` clears this memory.
- Hand occlusion is detected per cell from changes in the warped grid; OCR pauses while covered cells are present, the renderer hides overlays over detected skin, and occlusion does not stop optical-flow tracking or periodic re-detection.

## Tests

Run the automated tests from the project root:

```powershell
python -m pytest -q
```

The suite includes real-camera-frame recognition, word-search regression, background recognition responsiveness and latest-frame capture tests.

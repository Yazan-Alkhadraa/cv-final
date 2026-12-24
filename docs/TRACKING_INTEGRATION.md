# Tracking pipeline integration

The tracking package is connected to the existing application loop through the
same controller interface; no second camera loop is required.

```text
src/__main__.py
  -> factory.build(...)
      -> TrackingController(detector, reader, searcher, words)
  -> LiveLoop(source, controller, renderer)
      -> LiveLoop._step()
          -> controller.step(frame)
              -> SEARCH: asynchronous grid detection
              -> LOCK: LK tracking and stable-frame confirmation
              -> READ: asynchronous OCR samples + temporal voting + word search
              -> TRACK: continuous LK tracking, periodic OCR checks,
                        occlusion and paper-replacement checks
              -> LOST: clear the old sheet and return to SEARCH
          -> renderer.render(frame.image, scene, fps)
          -> cv2.imshow(...)
```

Detection and OCR use separate single-worker executors. Worker threads return
results only; the controller applies state transitions, temporal voting and
search results on the LiveLoop thread. This keeps UI calls from waiting for
contour detection or OCR.

Files added under `src/tracking/`:

- `state_machine.py`: explicit SEARCH/LOCK/READ/TRACK/LOST transitions.
- `optical_tracker.py`: forward/backward Lucas-Kanade flow, RANSAC homography,
  motion stability and blur score.
- `temporal_voting.py`: confidence-weighted voting, retaining secondary OCR
  candidates for the searcher's tolerant matching.
- `occlusion.py`: per-cell occlusion comparison in the warped grid.
- `paper_detector.py`: replacement detection after multiple confirmations.
- `controller.py`: asynchronous orchestration and `step(frame)` interface.

There are two intentionally different occlusion modules:

- `src/occlusion.py` retains the legacy image-space skin mask used by the
  renderer/alignment utilities.
- `src/tracking/occlusion.py` implements the new grid-cell reference detector.

The LiveLoop writes the controller's `get_statistics()` output under the
`tracking` key in `timing.json`. Pressing `r` resets both controller and renderer.

## Windows / Iriun run command

From the project root, with Iriun running on the phone and Windows:

```powershell
python -m src --source 1 --backend dshow --size 640x480 --fourcc none --threaded --words data/examples/live_camera_words.txt --debug
```

The `none` FOURCC setting leaves the virtual camera's native pixel format
untouched; it avoids requesting MJPG when the Iriun DirectShow stream reports
an unsupported/opaque FOURCC value.

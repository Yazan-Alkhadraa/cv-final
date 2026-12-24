# Live Pipeline Repair Notes

## Applied changes

1. The `python -m src` entry point now uses `LiveLoop` and the project's stage timer instead of the older synchronous loop.
2. Grid detection now runs on a worker thread. The live loop keeps displaying the newest camera frame while contour detection runs, and the detected pose is propagated to the current frame with optical flow.
3. Camera capture can run through `LatestFrameGrabber`. Camera-index sources default to this mode; stale queued frames are dropped in favor of the newest frame.
4. Camera backend, resolution, FOURCC, FPS and buffer size are now real CLI options. Windows defaults to DirectShow and 640x480/MJPG.
5. The controller implements `SEARCH -> LOCK -> READ -> TRACK`, with `LOST` for loss/reacquisition. OCR/search runs asynchronously so the UI loop does not wait for it.
6. The controller no longer rereads every 30 frames just because the word list produces no matches. New-sheet recognition requires repeated disagreement with the current reference. If the initial OCR is incomplete, it may retry on a newly detected frame after 45 frames, with at most three total attempts; successful all-word recognition stops retries.
7. OCR preprocessing no longer flips the entire grid when its median brightness is low and no longer applies the destructive page-wide morphological closing/division. It preserves rectified grid geometry and thresholds cells locally.
8. Template features are cached once; character/template correlations are batch-computed with NumPy. The previous per-cell HOG, contour and distance-transform comparisons were removed from the active classifier.
9. Rotation diagnostics are printed only once for the selected orientation, and debug grid images are written only when debug mode is enabled.
10. Word matches found in a rotated grid are mapped back to detector-grid coordinates before rendering.

## Regression evidence

- The bundled 640x480 camera video frame at index 150 is detected as a 10x10 grid.
- The updated reader recognizes the six words printed on that sample sheet: CAMERA, PIXEL, KERNEL, FILTER, CORNER and VISION.
- On the detected camera frame, one reader pass took approximately 0.037 seconds in the development container, versus 5.39 seconds for the original reader on the same frame (about 147x faster in this measurement).
- The four-orientation OCR/search pass took approximately 0.12 seconds in the development container and runs outside the UI thread.
- The initial camera frames in the bundled video are sometimes blurred. A 30-FPS replay of the full controller completed all six printed words after two limited retries (three OCR attempts total) as the sheet came into focus; retries are spaced by at least 45 frames and are capped.
- Grid detection on the bundled video took approximately 0.18–0.23 seconds per detection in the development container. It runs off the UI thread; during a 30-FPS replay the controller step had a median near 19.5 ms and a 95th percentile near 46.5 ms (hardware-dependent).
- All automated tests pass after the changes.

Timings depend on hardware, Python, OpenCV build, camera and image quality. The bundled video is a regression fixture, not a guarantee for every live camera environment.

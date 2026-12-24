# Capture and word-list fixes

This build contains three targeted changes:

1. Grid detection retries as soon as the previous asynchronous detection attempt completes (`DETECTION_RETRY_FRAMES = 1`) instead of waiting up to another eight source frames.
2. Initial OCR is bounded by `MAX_READ_ATTEMPTS`. When the five samples are not fully reliable, the controller performs a best-effort search using temporal candidate letters and then continues in TRACK instead of remaining in READ indefinitely. Candidate-based matches remain `DOUBT`, not `FOUND`.
3. `data/examples/live_camera_words.txt` now matches the photographed worksheet: CAMERA, PIXEL, KERNEL, FILTER, CORNER, VISION.

The photographed worksheet shows six target words, not eight. Use a different word list only when the physical worksheet itself has those exact words printed under “Find these words”.

Validation on the uploaded camera snapshot (`camera_frame_150.png`): grid detection returned 10x10 in 284.4 ms; OCR took 60.2 ms; all six listed target words were found. Automated tests: 93 passed.

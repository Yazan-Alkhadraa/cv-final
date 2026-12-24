# Tracking and Orientation Update

This update improves the live tracking and OCR path without changing grid detection or adding grid validation.

## Included changes

- **Tracking grace period:** three consecutive LK tracking failures are tolerated. The controller retains the last valid homography and word overlay during that short interruption. A fourth consecutive failure transitions to `LOST` and restarts detection. A recovered frame resets the failure counter and the stability counter.
- **Four-way OCR orientation search:** every asynchronous OCR sample is read at 0°, 90°, 180°, and 270°. The selected orientation is chosen using confirmed word matches first, doubtful matches second, then OCR coverage and confidence.
- **Coordinate preservation:** after choosing an OCR orientation, the cell matrix is rotated back into detector coordinates before temporal voting and word search. This keeps rendered word overlays aligned with the original homography.
- **Temporal voting:** each cell now prioritizes accumulated candidate confidence across the full voting window before the number of top-1 predictions. This reduces the effect of a few isolated top-1 OCR guesses when another letter is consistently supported as a close alternative.
- **Last-good-result protection:** an update that reduces the number of confirmed/doubtful word matches is ignored. When match counts are equal, a substantially lower-quality matrix is also ignored. A confirmed paper replacement or a cleared paper resets this comparison baseline.

## Deliberately not included

- No new grid-dimension, geometry, or detector-score validation was added.
- The grid detector and its candidate-selection behavior were not changed.

## Verification

- `python -m pytest -q`: **98 passed**.
- The real-camera regression frame was also processed at 0°, 90°, 180°, and 270°. All six expected words were found in each orientation, and the returned matrices remained in the original detector-coordinate shape.

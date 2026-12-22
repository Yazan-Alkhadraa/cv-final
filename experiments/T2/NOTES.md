# T2 method and limits (synthetic data only; repeat on real photos)

Method: binarise a downscaled frame -> contours -> convex quads -> for each, probe-warp,
remove frame/cell lines by morphological opening, test n = 8..16 against the projection
profile (blank cuts, inked centres) -> check square cells and filled-cell ratio -> keep best
-> cornerSubPix on the full frame -> final warp with 64 px cells.

Known limits

- All four frame corners must be visible to DETECT. A hand over the frame breaks it
  (about 20% success with a corner covered). Covered frames are T4's job (tracking).
- Median corner error is about 2 px (3 px with cell lines). cornerSubPix window not tuned.
- Synthetic sheets use an OpenCV font; real printed fonts are untested.

## Real-photo results for 2nd task (webcam, 9 snapshots)

- 6/9 detected. Added: fallback thresholds with closing, and a small shift in the projection profile.
- On the failed ones: no four-corner frame found. Likely causes:
  pale thin frame, dim light, distance, tilt, bent paper.

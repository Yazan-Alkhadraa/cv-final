# T2 method and limits (synthetic numbers predate the latest changes; re-measure)

Method: binarise a downscaled frame -> contours -> convex quads -> for each, probe-warp,
keep only letter-sized/shaped components (drops frame, cell lines, specks),
test n = 8..16 against the projection profile (blank cuts, inked centres, fitting an
outer margin of 0-5% and a small shift) -> check square cells and filled-cell ratio
-> keep best -> cornerSubPix on the full frame -> tighten corners to the letter centres
-> final warp with 64 px cells.

## Cell centres (cell map)

- Adaptive threshold on the final warp, then remove cell borders by morphological opening.
- Per padded cell crop, pick the letter-sized component nearest the middle.
- Take the median x per column and median y per row (outvotes noisy cells).
- Map back to the image with the inverse homography.
- Rows/columns with no detections fall back to the cell middle.

Known limits

- All four frame corners must be visible to DETECT. A hand over the frame breaks it
  (about 20% success with a corner covered). Covered frames are T4's job (tracking).
- Median corner error is about 2 px (3 px with cell lines). cornerSubPix window not tuned.
- Synthetic sheets use an OpenCV font; real printed fonts are untested.
- Letters touching grid lines can be dropped during grid analysis.
- Refined cell centres were checked visually on one snapshot only; no error measured.

## Real-photo results for 2nd task (webcam, 9 snapshots)

- 6/9 detected. Added: fallback thresholds with closing, and a small shift in the projection profile.
- On the failed ones: no four-corner frame found. Likely causes:
  pale thin frame, dim light, distance, tilt, bent paper.
- The 6/9 result should be re-run with the current code.

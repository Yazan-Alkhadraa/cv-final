## T2: Grid detection and cell map

### Grid structure (`structure.py`)

- `clean_ink`: keeps only letter-sized, letter-shaped components (replaces morphological line removal).
- `period_from_profile`: fits an outer margin (0-5%) in addition to a small shift.

### Cell centres (`geometry.py`)

- Before: geometric centre of each cell.
- `_letter_ink`: adaptive threshold, then removes cell borders.
- `_letter_centre`: picks the letter-sized component nearest the middle of a padded cell crop.
- `cell_map`: takes the median x per column and median y per row, then maps back with `H_inv`.

### Known limitation

- `clean_ink` can drop letters that touch grid lines.

## T5 (AI assisted: Claude)
- Merge of group code; fixed cell mapping after rotation; fixed sheet orientation across frames.
- Optical-flow fallback/periodic detection, hand and object occlusion, motion-aware smoothing.
- Synthetic measurement: experiments/T5/measure_projection.py (not yet verified on a real camera).

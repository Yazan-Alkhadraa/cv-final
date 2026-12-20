# T1 part 1: Video Source and Live Loop (status and findings)

Implemented: `video/source.py`, `video/timing.py`, `app.py`, `__main__.py`, `tools/probe_camera.py`,
`tools/record_clip.py`, `tools/make_synthetic_video.py`, tests (`tests/test_source.py`, `test_timing.py`, `test_app.py`).

FPS definition: per-frame FPS = 1 / (whole loop iteration: capture, process, render, HUD, display).
Reported figure = MEDIAN over the run, first 5 frames skipped (`timing.json`, HUD "run median").

## Measured in a cloud sandbox, headless (NO window, so display time is NOT included). Repeat on your own PC.
| What | Result |
| --- | --- |
| Read mp4 (720p) + draw baseline overlay + HUD, no processing | about 470 FPS median (capture 1.3 ms, HUD 0.5 ms) |
| Same loop with the baseline controller (full grid detection every frame) | about 32 FPS median (process 27 ms) |
| Reading a 720p PNG instead of a video frame | about 18 ms per frame: use video clips for FPS tests, not PNG folders |

## Downscaled detection (task 8), 40 synthetic frames, grid about 70% of the frame
| Long side | Detected | Corner error | Time |
| --- | --- | --- | --- |
| 1280 | 100% | 1.77 px | 25.6 ms |
| 960 | 100% | 1.82 px | 24.2 ms |
| 640 | 100% | 2.36 px | 21.9 ms |
| 480 | 88% | 3.06 px | 21.8 ms |

Finding: downscaling saves only 1 to 4 ms. Resize + threshold + contours take about 4.6 ms of the 24 ms; the rest is
candidate analysis inside T2 (probe warp, line removal, profile). Keep 960. Student B can save more time by analysing
candidates on a smaller probe (PROBE in `grid/detector.py`) and by testing the largest candidates first.

## Not done in this part (needs hardware or later parts)
- Real camera FPS: run `tools/probe_camera.py` on each team camera, then record the three replay clips with `tools/record_clip.py`.
- Whether `--threaded` helps: probe with `--work-ms 30 --threaded` on a real camera.
- Windows `waitKey(1)` can add several ms of timer granularity: read the display stage in the HUD on your own machine.

# T1 part 2: Noise and Blur (status and findings)

Implemented: `tools/degrade.py` (Gaussian and salt-and-pepper noise, three kinds of uneven light, artificial motion blur, PSNR),
`denoise()`, `binarize()` and `ConfigurablePreprocessor` in `video/preprocess.py` (`BasicPreprocessor` is unchanged, a test locks its output),
the options `--denoise none|gaussian|median|bilateral --ksize K --threshold adaptive|otsu` in `__main__.py`,
`experiments/T1/noise_blur_benchmark.py` (parts A, N, B, C, D, T, E), `tests/test_preprocess.py` (19 tests).
Repeat everything: `python -m experiments.T1.noise_blur_benchmark --n 20` (about 10 minutes; results in `results/noise_blur.json`,
example pictures in `results/noise_blur_examples.png`).

## How it was measured
* Data: synthetic frames from `tools/make_synthetic.py`, 20 per scenario (seeds 0 to 19, grids 8x8 to 16x16, random rotation).
  Degradations are applied in the order light, then motion blur, then noise. Noise sigma is per colour channel, before the gray
  conversion (gray sigma is about 0.67 of it). Parts B and C also carry mild sensor noise (sigma 5).
* PSNR: filtered gray image against the SHARP, NOISE-FREE image with the same lighting (dB, higher is closer).
* ink F1: binary grid against the true ink pixels. letters: share of cells read correctly by `TemplateProbe`, a small template matcher
  that knows the font. specks: tiny blobs (8 px or less) per cell left in the binary image, a reader-independent measure of noise that got through.
  detected: `ContourGridDetector` with that preprocessor finds the grid with the right number of rows and columns.
  `letters` and `ink F1` use the TRUE corners, so they measure only the pre-processing.
* Every cell below is written `Otsu / adaptive` when two numbers are shown.
* Time: median of 25 calls, a cloud sandbox with one core, OpenCV 5.0.0.93, no display. Repeat on your own PC.

## 1. The filters alone: PSNR and time (part A)
| filter | ms 640x480 | ms 960x540 | ms 1280x720 | PSNR gauss 10 | PSNR gauss 25 | PSNR s&p 3% | PSNR on clean |
|---|---:|---:|---:|---:|---:|---:|---:|
| (noisy input) | - | - | - | 32.0 | 24.1 | 20.2 | - |
| gaussian 3x3 | 0.1 | 0.2 | 0.1 | 28.5 | 26.6 | 25.6 | 28.9 |
| gaussian 5x5 | 0.1 | 0.3 | 0.3 | 26.2 | 25.2 | 25.0 | 26.4 |
| gaussian 7x7 | 0.2 | 0.4 | 0.7 | 24.2 | 23.7 | 23.7 | 24.3 |
| median 3x3 | 0.0 | 0.1 | 0.1 | 30.9 | 28.1 | 30.6 | 31.6 |
| median 5x5 | 0.4 | 0.6 | 1.0 | 25.4 | 25.0 | 25.1 | 25.3 |
| median 7x7 | 6.5 | 11.4 | 21.1 | 21.8 | 21.8 | 21.5 | 21.6 |
| bilateral d5 | 0.6 | 1.0 | 1.8 | 36.6 | 31.0 | 21.5 | 39.0 |
| bilateral d9 | 3.6 | 6.2 | 11.1 | 35.4 | 31.5 | 24.4 | 36.5 |

Thresholds alone, median ms per call:

| threshold | 640x480 | 960x540 | 1280x720 |
|---|---:|---:|---:|
| otsu | 0.11 | 0.22 | 0.30 |
| adaptive | 0.91 | 1.84 | 4.22 |

* `PSNR on clean` is the filter applied to a noise-free image: the damage a filter does to sharp letters (99 dB would be no damage).
  Thin text makes smoothing costly: a Gaussian 3x3 on a perfectly clean frame is already only 28.9 dB from the original,
  median 5x5 25.3 dB, while bilateral d5 keeps 39.0 dB.
* Light noise (sigma 10): only the bilateral filter beats the noisy input (32.0 dB to 36.6 / 35.4). Gaussian and median LOWER the PSNR.
  Heavier noise (sigma 25): Gaussian 3x3 +2.5 dB, median 3x3 +4.0, bilateral +6.9 / +7.4.
* Salt-and-pepper 3%: median 3x3 is far better (20.2 to 30.6 dB). Bilateral d5 hardly helps (21.5): an impulse differs so much
  from its neighbours that the filter treats it as an edge and keeps it. Gaussian gets 25.6 dB by smearing it.
* Time at 960x540 (the size the detector works on): Gaussian and median 3x3 about 0.1 to 0.3 ms, median 5x5 0.6 ms, bilateral d5 1.0 ms,
  bilateral d9 6.2 ms. Median 7x7 jumps to 11 ms (21 ms at 720p): do not go above 5. Otsu costs 0.22 ms, adaptive 1.84 ms.

## 2. Uneven lighting (part B)
Baseline filter (Gaussian 3x3), `Otsu / adaptive`:

| lighting | letters read | ink F1 | grid detected |
|---|---:|---:|---:|
| none | 0.98 / 1.00 | 0.95 / 0.92 | 1.00 / 1.00 |
| ramp | 0.98 / 1.00 | 0.95 / 0.93 | 1.00 / 1.00 |
| spot | 0.98 / 1.00 | 0.94 / 0.92 | 1.00 / 1.00 |
| shadow | 0.49 / 1.00 | 0.32 / 0.93 | 0.00 / 1.00 |

![examples](results/noise_blur_examples.png)
(`results/noise_blur_examples.png`: the same shadowed, noisy crop with each filter; middle row Otsu, bottom row adaptive.)

Grid detected, per filter, `Otsu / adaptive`:

| lighting | none | gaussian 3x3 | gaussian 5x5 | median 3x3 | median 5x5 | bilateral d5 | bilateral d9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.85 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| ramp | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.60 / 0.95 | 1.00 / 1.00 | 1.00 / 1.00 |
| spot | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.70 / 1.00 | 1.00 / 1.00 | 0.95 / 1.00 |
| shadow | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 0.90 | 0.00 / 1.00 | 0.00 / 1.00 |

Letters read, per filter, `Otsu / adaptive`:

| lighting | none | gaussian 3x3 | gaussian 5x5 | median 3x3 | median 5x5 | bilateral d5 | bilateral d9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 0.99 / 1.00 | 0.98 / 1.00 | 0.95 / 1.00 | 0.99 / 1.00 | 0.95 / 0.97 | 0.99 / 1.00 | 0.98 / 0.99 |
| ramp | 0.99 / 1.00 | 0.98 / 1.00 | 0.96 / 1.00 | 0.98 / 1.00 | 0.95 / 0.98 | 0.98 / 1.00 | 0.95 / 0.98 |
| spot | 0.99 / 1.00 | 0.98 / 1.00 | 0.96 / 1.00 | 0.98 / 1.00 | 0.95 / 0.97 | 0.98 / 1.00 | 0.96 / 0.99 |
| shadow | 0.50 / 1.00 | 0.49 / 1.00 | 0.48 / 1.00 | 0.49 / 1.00 | 0.48 / 0.98 | 0.49 / 1.00 | 0.48 / 0.98 |

PSNR of the filtered image against the sharp image with the same lighting (dB):

| lighting | none | gaussian 3x3 | gaussian 5x5 | median 3x3 | median 5x5 | bilateral d5 | bilateral d9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 37.8 | 28.8 | 26.4 | 31.5 | 25.4 | 38.2 | 36.3 |
| ramp | 37.5 | 31.5 | 29.1 | 33.9 | 28.1 | 39.7 | 34.4 |
| spot | 37.5 | 30.1 | 27.8 | 32.7 | 26.7 | 38.7 | 35.5 |
| shadow | 37.6 | 31.2 | 28.8 | 33.8 | 27.9 | 38.7 | 34.0 |

* A smooth ramp or a spot of light is harmless for both thresholds. A hard shadow over half of the paper is not: Otsu picks one
  threshold for the whole page, the shadowed half falls below it and becomes ink (F1 0.32), only the lit half is read (letters about 0.5)
  and the grid is NEVER found (0.00). Adaptive does not notice the shadow (letters 1.00, grid 1.00).
* No filter changes this: the Otsu shadow result is 0.48 to 0.50 for all seven. Smoothing removes noise, not a light gradient:
  the cure for uneven light is the choice of threshold.
* PSNR differs between lightings (for example Gaussian 3x3: 28.8 dB even light, 31.5 dB with the ramp) only because dark
  areas have lower contrast and so smaller absolute errors. It is not a measure of the lighting.
* Median 5x5 is the filter that clearly hurts under ordinary light, mostly with Otsu (grid found in 0.60 to 0.85 of the frames): it
  seems to erode the thin lines of the letters and of the frame; the cause was not investigated.

## 3. Noise: binary image, grid detection and letters (part N)
Grid detected, `Otsu / adaptive`:

| noise | none | gaussian 3x3 | gaussian 5x5 | median 3x3 | median 5x5 | bilateral d5 | bilateral d9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.90 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| gauss s=10 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.75 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 |
| gauss s=25 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 0.95 | 1.00 / 1.00 | 0.70 / 1.00 | 1.00 / 0.95 | 1.00 / 1.00 |
| gauss s=50 | 1.00 / 0.00 | 1.00 / 0.25 | 1.00 / 0.80 | 1.00 / 0.15 | 0.65 / 0.95 | 1.00 / 0.75 | 1.00 / 1.00 |
| salt&pepper 3% | 0.95 / 1.00 | 0.95 / 0.85 | 0.95 / 0.00 | 0.90 / 1.00 | 0.80 / 1.00 | 0.95 / 1.00 | 1.00 / 1.00 |
| salt&pepper 10% | 1.00 / 0.40 | 1.00 / 0.00 | 0.90 / 0.00 | 0.95 / 0.65 | 0.70 / 1.00 | 1.00 / 0.90 | 0.95 / 1.00 |

ink F1, `Otsu / adaptive`:

| noise | none | gaussian 3x3 | gaussian 5x5 | median 3x3 | median 5x5 | bilateral d5 | bilateral d9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 0.96 / 0.94 | 0.95 / 0.92 | 0.94 / 0.91 | 0.96 / 0.94 | 0.95 / 0.94 | 0.97 / 0.95 | 0.97 / 0.96 |
| gauss s=10 | 0.97 / 0.93 | 0.95 / 0.92 | 0.94 / 0.91 | 0.96 / 0.94 | 0.95 / 0.94 | 0.97 / 0.95 | 0.97 / 0.96 |
| gauss s=25 | 0.97 / 0.78 | 0.95 / 0.84 | 0.94 / 0.87 | 0.96 / 0.86 | 0.95 / 0.93 | 0.97 / 0.91 | 0.96 / 0.96 |
| gauss s=50 | 0.96 / 0.61 | 0.95 / 0.66 | 0.94 / 0.71 | 0.96 / 0.68 | 0.95 / 0.80 | 0.96 / 0.73 | 0.95 / 0.90 |
| salt&pepper 3% | 0.90 / 0.81 | 0.91 / 0.77 | 0.92 / 0.75 | 0.94 / 0.83 | 0.94 / 0.89 | 0.91 / 0.83 | 0.95 / 0.85 |
| salt&pepper 10% | 0.76 / 0.62 | 0.78 / 0.59 | 0.84 / 0.57 | 0.85 / 0.65 | 0.91 / 0.74 | 0.79 / 0.66 | 0.88 / 0.70 |

Specks per cell, `Otsu / adaptive` (lower is better):

| noise | none | gaussian 3x3 | gaussian 5x5 | median 3x3 | median 5x5 | bilateral d5 | bilateral d9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 0.0 / 0.0 | 0.2 / 0.0 | 0.9 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.0 / 0.0 | 0.7 / 0.0 |
| gauss s=10 | 0.0 / 6.5 | 0.2 / 0.4 | 1.0 / 0.0 | 0.0 / 0.2 | 0.0 / 0.0 | 0.0 / 0.0 | 0.8 / 0.0 |
| gauss s=25 | 0.0 / 38.5 | 0.3 / 15.3 | 1.1 / 7.1 | 0.0 / 11.2 | 0.0 / 1.8 | 0.0 / 5.6 | 1.1 / 0.1 |
| gauss s=50 | 0.1 / 42.8 | 0.5 / 23.1 | 1.0 / 14.8 | 0.0 / 18.0 | 0.0 / 6.9 | 0.1 / 13.4 | 1.5 / 1.9 |
| salt&pepper 3% | 10.7 / 2.8 | 9.0 / 1.1 | 4.3 / 1.0 | 3.2 / 4.7 | 0.1 / 3.1 | 10.9 / 4.1 | 6.3 / 6.4 |
| salt&pepper 10% | 28.1 / 8.4 | 25.7 / 3.6 | 12.4 / 3.1 | 12.1 / 10.2 | 1.0 / 6.9 | 29.1 / 11.9 | 21.9 / 17.4 |

Letters read, `Otsu / adaptive`:

| noise | none | gaussian 3x3 | gaussian 5x5 | median 3x3 | median 5x5 | bilateral d5 | bilateral d9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 0.99 / 1.00 | 0.98 / 1.00 | 0.95 / 1.00 | 0.99 / 1.00 | 0.95 / 0.97 | 0.99 / 1.00 | 0.98 / 0.99 |
| gauss s=10 | 1.00 / 1.00 | 0.98 / 1.00 | 0.95 / 0.99 | 0.99 / 1.00 | 0.95 / 0.97 | 0.99 / 1.00 | 0.98 / 0.99 |
| gauss s=25 | 0.99 / 1.00 | 0.98 / 1.00 | 0.95 / 0.99 | 0.99 / 1.00 | 0.95 / 0.98 | 0.99 / 1.00 | 0.97 / 0.99 |
| gauss s=50 | 0.99 / 1.00 | 0.98 / 1.00 | 0.96 / 0.99 | 0.98 / 0.99 | 0.95 / 0.98 | 0.99 / 1.00 | 0.97 / 0.99 |
| salt&pepper 3% | 0.99 / 1.00 | 0.97 / 1.00 | 0.96 / 0.99 | 0.98 / 0.99 | 0.95 / 0.98 | 0.99 / 1.00 | 0.98 / 0.99 |
| salt&pepper 10% | 0.98 / 0.99 | 0.97 / 0.99 | 0.96 / 0.98 | 0.97 / 0.99 | 0.95 / 0.97 | 0.98 / 0.99 | 0.97 / 0.99 |

* The template matcher is almost immune to noise (0.95 or better in every row, even sigma 50 and 10% impulses): it adds up
  evidence over a whole cell. So letter accuracy cannot choose the filter. A reader that depends on clean strokes
  (contours, skeleton) would behave like the `ink F1` and `specks` tables instead.
* Adaptive threshold is the noise-sensitive one: with no filter it leaves 38 specks per cell at sigma 25 and the grid is not found at sigma 50 (0.00).
  Otsu stays clean (detection 1.00 even at sigma 50, except with median 5x5) but cannot cope with shadows (section 2).
* The baseline (Gaussian 3x3 + adaptive) is enough up to sigma 25 (detection 1.00). At sigma 50 it finds the grid in 0.25 of the frames.
  Bilateral d9 keeps detection at 1.00 (F1 0.90); median 5x5 gives 0.95 (F1 0.80).
* Impulse noise: Gaussian 5x5 + adaptive loses the grid completely at 3% (0.00; the reason was not investigated, smeared impulses
  are the likely one). Grid detected with adaptive at 10% impulses: median 5x5 1.00, bilateral d9 1.00, bilateral d5 0.90,
  median 3x3 0.65, no filter 0.40, Gaussian 3x3 0.00, Gaussian 5x5 0.00.
* A bigger kernel is not better by default: median 5x5 and Gaussian 5x5 cost 4 to 5 points of letter accuracy under Otsu (0.95 against 0.99)
  and median 5x5 still 2 to 3 points under adaptive, because the strokes are only a few pixels wide.

## 4. Artificial motion blur (part C)
L is the length of the blur in pixels (a cell is roughly 40 to 60 px wide here). Baseline filter, `Otsu / adaptive`:

| blur (length, direction) | PSNR, no filter (dB) | letters read | grid detected |
|---|---:|---:|---:|
| none | 37.8 | 0.98 / 1.00 | 1.00 / 1.00 |
| L=5 horiz | 25.4 | 0.88 / 0.95 | 1.00 / 1.00 |
| L=9 horiz | 22.0 | 0.39 / 0.65 | 0.95 / 1.00 |
| L=15 horiz | 20.1 | 0.10 / 0.31 | 0.30 / 0.55 |
| L=9 diag 45 | 21.6 | 0.29 / 0.53 | 0.95 / 1.00 |
| L=15 vertical | 20.1 | 0.11 / 0.28 | 0.40 / 0.55 |

Adaptive threshold, every filter, `letters / grid detected`:

| blur | none | gaussian 3x3 | gaussian 5x5 | median 3x3 | median 5x5 | bilateral d5 | bilateral d9 |
|---|---:|---:|---:|---:|---:|---:|---:|
| none | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.97 / 1.00 | 1.00 / 1.00 | 0.99 / 1.00 |
| L=5 horiz | 0.95 / 1.00 | 0.95 / 1.00 | 0.95 / 1.00 | 0.95 / 1.00 | 0.94 / 1.00 | 0.95 / 1.00 | 0.94 / 1.00 |
| L=9 horiz | 0.64 / 1.00 | 0.65 / 1.00 | 0.65 / 1.00 | 0.64 / 1.00 | 0.65 / 1.00 | 0.65 / 1.00 | 0.66 / 1.00 |
| L=15 horiz | 0.31 / 0.55 | 0.31 / 0.55 | 0.31 / 0.50 | 0.31 / 0.65 | 0.31 / 0.65 | 0.31 / 0.50 | 0.28 / 0.30 |
| L=9 diag 45 | 0.53 / 1.00 | 0.53 / 1.00 | 0.52 / 1.00 | 0.52 / 1.00 | 0.52 / 1.00 | 0.52 / 1.00 | 0.53 / 1.00 |
| L=15 vertical | 0.29 / 0.65 | 0.28 / 0.55 | 0.27 / 0.55 | 0.29 / 0.60 | 0.28 / 0.60 | 0.27 / 0.55 | 0.25 / 0.35 |

* Letters survive a blur of 5 px (0.95), are half lost at 9 px (0.65, 0.53 diagonally) and are gone at 15 px (0.31). The grid is still
  found at 9 px (1.00) and mostly lost at 15 px (0.30 to 0.65). So detection tolerates more blur than reading does.
* The filters change nothing here (letters within 0.04 of each other) and cannot restore detail; from L = 9 on, the PSNR of every
  filtered frame is within 0.5 dB of the unfiltered one (and never above it). Bilateral d9 is the worst at 15 px (detection 0.30).
* Adaptive beats Otsu on blurred letters too (0.65 against 0.39 at 9 px): blur lowers the contrast of the strokes, and a
  local threshold follows that.
* Blur cannot be cured in software here. It has to be prevented (light, a short exposure, a steady phone), or such frames can be
  skipped. Rejecting blurred frames (for example with the variance of the Laplacian) is a candidate for T1 part 3; it was not built.

## 5. Adaptive block size (part D)
| case (Gaussian 3x3 first, C = 10) | ink F1 | letters | specks/cell |
|---|---:|---:|---:|
| none block=33 | 0.93 | 1.00 | 0.01 |
| none block=65 | 0.90 | 0.97 | 0.01 |
| none block=129 | 0.85 | 0.96 | 0.06 |
| none block=default | 0.92 | 1.00 | 0.01 |
| none otsu | 0.95 | 0.98 | 0.17 |
| shadow block=33 | 0.93 | 1.00 | 0.08 |
| shadow block=65 | 0.92 | 0.99 | 0.06 |
| shadow block=129 | 0.86 | 0.95 | 0.18 |
| shadow block=default | 0.93 | 1.00 | 0.04 |
| shadow otsu | 0.32 | 0.49 | 0.05 |

The default (1/20 of the short side, 25 to 51 px on the warped grid depending on the grid size) is as good as block 33, the best tested;
bigger blocks (65, 129) lose F1 and letters.
Otsu has the best F1 on even light (0.95) but not the best letters (0.98 against 1.00) and fails in the shadow.

## 6. What each preprocessor costs inside the detector (part T)
Median ms for one `ContourGridDetector.detect()` on a 1280x720 frame:

| filter | Otsu | adaptive |
|---|---:|---:|
| none | 26.0 | 25.8 |
| gaussian 3x3 | 24.6 | 23.5 |
| gaussian 5x5 | 25.7 | 24.2 |
| median 3x3 | 24.1 | 22.9 |
| median 5x5 | 24.6 | 24.0 |
| bilateral d5 | 26.7 | 27.6 |
| bilateral d9 | 44.8 | 41.6 |

Only bilateral d9 matters: about +17 ms per frame (23.5 to 41.6 ms with adaptive), the detector alone drops from about 42 to 24 FPS.
The detector calls the threshold on the whole frame and on every candidate it analyses, so the filter cost is paid several times.
Bilateral d5 adds about 4 ms.

## What to use (decision for Student A)
1. Threshold: keep ADAPTIVE. Otsu has no reading advantage and loses the grid in a shadow, which is the normal situation when a
   hand or the phone is over the paper.
2. Filter, normal light (sensor noise up to about sigma 25): keep Gaussian 3x3. It costs nothing and detection is 1.00.
3. Filter, grainy picture (dim room, high ISO) or a bad link with dropped pixels: `--denoise median --ksize 5` is the cheap
   choice (no extra time, detection 0.90 to 1.00 in every lighting and noise case measured, where 0.90 is the shadow, but 2 to 3 points fewer letters).
   `--denoise bilateral --ksize 9` is the most robust (detection 1.00 in every lighting and noise case measured, not under heavy blur)
   at about +17 ms per frame.
4. Do not use: Gaussian 5x5 (loses the grid with impulse noise; 7x7 was not run through the detector), median 7x7 or larger (11 ms and more),
   median 5x5 with Otsu, Otsu alone.
5. Try it on the real camera before trusting it: `python -m ar_wordsearch --source 1 --words data/words.txt --debug --denoise median --ksize 5`
   and press `s` (with `l` for the label) to save snapshots under each condition.

## Not done, limits
* Synthetic data only: one font, flat paper, a perfect printer. Real photos (iPhone, webcam) may behave differently; the synthetic noise is
  independent per pixel, real noise is correlated after demosaicing and JPEG, and it grows when the light is low.
* `TemplateProbe` knows the font. It is a measuring stick for comparing rows, NOT the T3 reader, and absolute letter numbers are optimistic.
* 20 frames per scenario: a detection rate moves in steps of 0.05 and its standard error can reach 0.1, so differences below 0.1 are not
  significant. The big effects above (Otsu in a shadow, adaptive without a filter at sigma 50, bilateral d9 cost) are far larger than that.
* The motion blur is linear and uniform over the frame. Real blur from a rotating hand, or defocus, is different.
* The adaptive offset C = 10 and the Gaussian weighting were not tuned. Only one shadow shape and strength was tested.
* Not built: choosing the filter automatically from an estimate of the noise level, deblurring, and blurred-frame rejection.

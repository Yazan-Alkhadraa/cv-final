# Real-Time AR Word Search Solver

Classical computer vision only (Python, OpenCV, NumPy). No ML, no OCR, no pre-trained models.

## Run
    pip install -r requirements.txt
 
    python -m ar_wordsearch --source 0 --words data/words.txt --debug

Keys: q/Esc quit, p or space pause, s snapshot (PNG + JSON in snapshots/), l set the snapshot label,
h show/hide the FPS block, r reset. On exit `timing.json` holds the median FPS and per-stage times.

Camera options: `--size 1280x720 --backend auto|dshow|msmf|v4l2 --fourcc MJPG --threaded --mirror`.
Check what your camera really delivers first:  `python tools/probe_camera.py --index 0 --threaded --work-ms 30`
A phone camera can be used as a normal camera (virtual webcam app: `--source 1`) or as a network stream
(`--source "http://<phone-ip>:<port>/video"`).
Pre-processing options: `--denoise none|gaussian|median|bilateral --ksize 5 --threshold adaptive|otsu`
(default = the baseline: gaussian 3 + adaptive). Which one to pick, and why: `experiments/T1/NOTES.md`.

Replay clips for regression tests (no camera needed):
    python tools/make_synthetic_video.py --out data/clips
    python -m ar_wordsearch --source data/clips/rotating.mp4 --words data/words.txt --loop
Record real ones:  `python tools/record_clip.py --source 0 --out data/clips/still.mp4 --seconds 15`

Noise / blur / lighting experiment (T1 part 2, about 10 minutes; `--parts A` for a quick look):
    python -m experiments.T1.noise_blur_benchmark --n 20

## Work without waiting for teammates
    # fake the parts that do not exist yet, using one synthetic frame and its ground truth
    mkdir -p data/one && cp data/synth/000.png data/one/
    python -m ar_wordsearch --source data/one --words data/words.txt \
        --fake reader,searcher --truth data/synth/000.json
(With --fake, an image folder loops until you press q.)

## Rules
1. Edit only the files you own (see CODEOWNERS).
2. `contracts.py` and `fakes.py` are frozen. Changes need a PR approved by every affected owner.
3. Keep your class name and method signatures; `factory.py` depends on them.
4. Branch `tN/<topic>`, small PRs, one reviewer, tests green before merge. Merge at least every 2 days.
5. Log AI assistance in your own `docs/ai_log/TN.md`; they are concatenated into AI_LOG.md at the end.

## Status
T2 (grid detection) implemented. T1 part 1 (video source, live loop, timing) and part 2 (noise and blur: filters, thresholds, motion blur) implemented; T1 part 3 not started. T3, T4, T5 are baselines or stubs.

## Camera on Windows vs WSL (measured on the team laptop, 640x480)
A webcam can be used by one side at a time. Over USB/IP (usbipd, WSL) the median FPS looks fine (28) but frames
vanish in bursts (about 200 ms gaps: 290 to 470 frames slower than 100 ms per 1700-1800 frames, mean FPS 17 to 20).
Directly on Windows (`--backend dshow`) the same camera gave mean 30.0 FPS and no frame slower than 100 ms.
Read `mean_fps`, `slowest_5_percent_fps` and `stalls_over_100ms` in `timing.json`, not only the median.
Camera settings that mattered: `--buffer-size 4` (1 halves the FPS on V4L2), `--size 640x480`, MJPG (V4L2).
Hand the camera back and forth (PowerShell as administrator; BUSID from `usbipd list`):

    usbipd bind --busid <BUSID>; usbipd attach --wsl --busid <BUSID>        # to WSL
    usbipd detach --busid <BUSID>; usbipd unbind --busid <BUSID>            # back to Windows


## Generate Synthetic Data

Run the following command from the project root directory.

**Linux / WSL:**
```bash
# مجلد صور
python -m ar_wordsearch --source data/suite/uneven_light --words data/suite/words.txt --loop
# فيديو
python -m ar_wordsearch --source data/suite/videos/shaky_motion_blur.mp4 --words data/suite/words.txt --loop


# مجموعات محددة فقط، وبدون فيديو
python tools/make_test_suite.py --out data/suite --groups gaussian_noise motion_blur --no-video
# أسرع وأصغر: ورقة أساس واحدة بدل اثنتين
python tools/make_test_suite.py --out data/suite --bases 1
# كلماتك أنت (إنجليزية A-Z فقط)
python tools/make_test_suite.py --out data/suite --words CAT DOG TREE HOUSE


اساسي
python tools/make_test_suite.py --out data/suite

اختبار اساسي
python tools/browse_suite.py --source data/suite --panel-width 800
```



This command generates 5 synthetic word-search images along with their corresponding Ground Truth JSON files inside `data/examples/synth`.
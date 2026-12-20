"""Find out what a camera REALLY delivers. Run it on every team member's camera on day 1.

    python tools/probe_camera.py --index 0
    python tools/probe_camera.py --index 0 --size 640x480 --backends v4l2 --fourccs MJPG --threaded --work-ms 30 --compare-dynamic
    python tools/probe_camera.py --index 0 --backends auto,dshow --fourccs MJPG,YUY2,none --work-ms 30 --threaded

For each backend / pixel-format pair: settings read back, measured FPS over --frames frames, and the
slowest frame. --work-ms simulates processing per frame; with --threaded the same test also runs through
the newest-frame reader, so you can see whether it helps (fewer stale frames, `dropped` > 0 is normal).
"""
import argparse
import json
import sys
import time
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar_wordsearch.video.source import BACKENDS, LatestFrameGrabber, SourceError, backend_flag, open_camera, set_dynamic_framerate  # noqa: E402


def measure(cap, frames, work_ms, threaded):
    grabber = LatestFrameGrabber(cap) if threaded else None
    if grabber:
        grabber.start()
    seq, intervals, delivered, last = 0, [], 0, None
    try:
        for n in range(10 + frames):                       # first 10 are warm-up
            if grabber:
                got = grabber.latest(seq, 2.0)
                if got is None:
                    break
                seq = got[2]
            else:
                ok, _img = cap.read()
                if not ok:
                    break
            now = time.perf_counter()
            if n >= 10:
                delivered += 1
                if last is not None:
                    intervals.append(now - last)
            last = now
            if work_ms:
                time.sleep(work_ms / 1000)
        dropped = (grabber.seq - 10 - delivered) if grabber else 0
    finally:
        if grabber:
            grabber.stop()
    if len(intervals) < 2:
        return None
    t = np.asarray(intervals)
    return dict(fps=round(1 / float(np.mean(t)), 1), median_fps=round(1 / float(np.median(t)), 1),
                slowest_frame_ms=round(1000 * float(t.max()), 1), dropped=max(0, dropped))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", type=int, default=0)
    ap.add_argument("--size", default="640x480")
    ap.add_argument("--backends", default="auto")
    ap.add_argument("--fourccs", default="MJPG,none", help="comma list; 'none' = driver default")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--buffer-size", type=int, default=4)
    ap.add_argument("--work-ms", type=float, default=0.0)
    ap.add_argument("--threaded", action="store_true", help="also test the newest-frame reader")
    ap.add_argument("--compare-dynamic", action="store_true",
                    help="Linux: test every case with exposure_dynamic_framerate ON and OFF (needs v4l2-ctl)")
    ap.add_argument("--out", default="probe_camera.json")
    args = ap.parse_args()
    size = tuple(int(v) for v in args.size.lower().split("x"))
    rows = []
    modes = [True, False] if args.compare_dynamic else [None]
    print(f"{'backend':10s} {'asked':6s} {'got':6s} {'size':10s} {'mode':9s} {'dynfps':>6s} {'FPS':>6s} {'median':>7s} {'slowest ms':>11s} {'dropped':>8s}")
    for backend in args.backends.split(","):
        for fourcc in args.fourccs.split(","):
            for dyn in modes:
                if dyn is not None and set_dynamic_framerate(args.index, dyn) is None:
                    print("           ! --compare-dynamic needs Linux + v4l2-ctl; skipped")
                    continue
                for threaded in ([False, True] if args.threaded else [False]):
                    mode = "threaded" if threaded else "direct"
                    dyn_label = "-" if dyn is None else ("on" if dyn else "off")
                    try:
                        cap, report = open_camera(args.index, size, backend.strip(), fourcc.strip(), 30, args.buffer_size)
                    except SourceError as error:
                        print(f"{backend:10s} {fourcc:6s} failed: {error}")
                        rows.append(dict(backend_asked=backend, asked=fourcc, mode=mode, dynamic_fps=dyn_label, error=str(error)))
                        continue
                    try:
                        result = measure(cap, args.frames, args.work_ms, threaded)
                    finally:
                        cap.release()
                    row = dict(backend_asked=backend, asked=fourcc, mode=mode, dynamic_fps=dyn_label, **report, result=result)
                    rows.append(row)
                    got = f"{report['width']}x{report['height']}"
                    r = result or {}
                    print(f"{backend:10s} {fourcc:6s} {report['fourcc'] or '?':6s} {got:10s} {mode:9s} {dyn_label:>6s} "
                          f"{r.get('fps', '-'):>6} {r.get('median_fps', '-'):>7} {r.get('slowest_frame_ms', '-'):>11} {r.get('dropped', '-'):>8}")
                    for w in report["warnings"]:
                        print(f"           ! {w}")
    if args.compare_dynamic:
        set_dynamic_framerate(args.index, False)        # leave the camera in the fast state
    Path(args.out).write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"saved {args.out}. Pick the row with the highest real FPS at {args.size}; use its backend and format.")


if __name__ == "__main__":
    main()

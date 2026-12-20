"""Owner: Student A.   python -m ar_wordsearch --source 0 --words words.txt"""
import argparse
import logging
import sys
from .app import LiveLoop
from .factory import build
from .video.preprocess import DENOISERS, THRESHOLDS, BasicPreprocessor, ConfigurablePreprocessor
from .video.source import SourceError, VideoSource


def load_words(path):
    with open(path, encoding="utf-8-sig") as fh:
        return [line.strip().upper() for line in fh if line.strip()]


def parse_size(text):
    try:
        w, h = text.lower().split("x")
        return int(w), int(h)
    except ValueError:
        raise argparse.ArgumentTypeError("size must look like 1280x720")


def make_parser():
    ap = argparse.ArgumentParser(prog="ar_wordsearch")
    ap.add_argument("--source", default="0", help="camera index, video file or image folder")
    ap.add_argument("--words", required=True, help="text file, one word per line")
    ap.add_argument("--mirror", action="store_true", help="webcam shows a mirror image: flip it back")
    cam = ap.add_argument_group("camera")
    cam.add_argument("--size", type=parse_size, default=(640, 480), help="default 640x480 (stable over USB/IP)")
    cam.add_argument("--backend", default="auto", help="auto, dshow, msmf, v4l2, avfoundation, gstreamer")
    cam.add_argument("--fourcc", default="MJPG", help="camera pixel format; 'none' leaves the driver default")
    cam.add_argument("--camera-fps", type=int, default=30)
    cam.add_argument("--buffer-size", type=int, default=4, help="V4L2 buffers; 1 halves the FPS on this webcam, use 2-4")
    cam.add_argument("--threaded", action="store_true", help=argparse.SUPPRESS)   # kept: threaded is now the default
    cam.add_argument("--no-threaded", action="store_true", help="read the camera in the main loop instead of a thread")
    cam.add_argument("--no-fallback", action="store_true", help="do not step down to a smaller size if no frames arrive")
    cam.add_argument("--no-fix-fps", action="store_true",
                     help="Linux: do not switch off exposure_dynamic_framerate (webcams halve FPS in dim light)")
    pre = ap.add_argument_group("pre-processing (see experiments/T1/NOTES.md for which to choose)")
    pre.add_argument("--denoise", choices=DENOISERS, default="gaussian", help="filter before the threshold")
    pre.add_argument("--ksize", type=int, default=3, help="filter size (odd); bilateral: diameter")
    pre.add_argument("--threshold", choices=THRESHOLDS, default="adaptive", help="adaptive follows the light, otsu is global")
    ap.add_argument("--loop", action="store_true", help="restart a video file or folder at the end")
    out = ap.add_argument_group("output")
    out.add_argument("--no-hud", action="store_true", help="start with the FPS/timing block hidden (key h)")
    out.add_argument("--no-display", action="store_true", help="no window (benchmarks and tests)")
    out.add_argument("--max-frames", type=int)
    out.add_argument("--snapshot-dir", default="snapshots")
    out.add_argument("--label", default="", help="text stored with every snapshot (key l changes it)")
    out.add_argument("--timing-out", default="timing.json")
    out.add_argument("--debug", action="store_true", help="print the timing block to the console every 30 frames")
    dev = ap.add_argument_group("development")
    dev.add_argument("--fake", default="", help="detector,reader,searcher")
    dev.add_argument("--truth", help="ground-truth JSON used by --fake")
    return ap


def make_preprocessor(args):
    """The baseline unless the user changed a pre-processing option."""
    if (args.denoise, args.ksize, args.threshold) == ("gaussian", 3, "adaptive"):
        return BasicPreprocessor()
    return ConfigurablePreprocessor(args.denoise, args.ksize, args.threshold)


def main(argv=None):
    args = make_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    fake = tuple(filter(None, args.fake.split(",")))
    try:
        preprocessor = make_preprocessor(args)
    except ValueError as error:
        sys.exit(f"error: {error}")
    controller, renderer = build(load_words(args.words), fake, args.truth, preprocessor)
    try:
        source = VideoSource(args.source, args.mirror, args.size, loop=args.loop or bool(fake),
                             backend=args.backend, fourcc=args.fourcc, fps=args.camera_fps,
                             buffer_size=args.buffer_size, threaded=not args.no_threaded,
                             fallback=not args.no_fallback, fix_dynamic_fps=not args.no_fix_fps)
    except SourceError as error:
        sys.exit(f"error: {error}")
    print(source.describe())
    print("pre-processing:", getattr(preprocessor, "describe", lambda: "baseline")())
    loop = LiveLoop(source, controller, renderer, show=not args.no_display, hud=not args.no_hud,
                    debug=args.debug, snapshot_dir=args.snapshot_dir, label=args.label,
                    max_frames=args.max_frames, timing_path=args.timing_out)
    try:
        summary = loop.run()
    except SourceError as error:
        sys.exit(f"error: {error}")
    print(f"median FPS {summary.get('median_fps')} over {summary.get('frames')} frames; "
          f"stage ms {summary.get('stage_median_ms')}  -> {args.timing_out}")


if __name__ == "__main__":
    main()

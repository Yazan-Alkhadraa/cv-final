"""Run the real-time AR Word Search pipeline.

Example:
    python -m src --source 0 --words data/examples/words.txt --debug
"""
from __future__ import annotations

import argparse
import sys

from .app import LiveLoop
from .factory import build
from .video.source import SourceError, VideoSource
from .video.preprocess import BasicPreprocessor, ConfigurablePreprocessor
from .build_arabic import build as build_arabic
from .search.arabic_engine import load_words as load_arabic_words



def load_words(path):
    with open(path, encoding="utf-8-sig") as fh:
        words = [line.strip().upper() for line in fh if line.strip()]
    if not words:
        raise ValueError(f"word list is empty: {path}")
    return words


def parse_size(value):
    try:
        width, height = (int(part) for part in value.lower().split("x", 1))
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("size must look like 640x480")
    if width < 160 or height < 120:
        raise argparse.ArgumentTypeError("camera size is too small")
    return width, height
    

def make_parser():
    ap = argparse.ArgumentParser(prog="src")
    ap.add_argument("--source", default="0", help="camera index, video file or image folder")
    ap.add_argument("--words", required=True)
    ap.add_argument("--lang", choices=("en", "ar"), default="en")
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--free-path", action="store_true", help="Enable B2 bent word search")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--loop", action="store_true", help="loop video/folder sources")
    ap.add_argument("--fake", default="", help="dev only: detector,reader,searcher")
    ap.add_argument("--truth", help="dev only: ground-truth JSON used by --fake")

    # Camera settings. On Windows DirectShow is the preferred webcam backend.
    default_backend = "dshow" if sys.platform == "win32" else "auto"
    ap.add_argument("--backend", choices=("auto", "dshow", "msmf", "v4l2"), default=default_backend)
    ap.add_argument("--size", type=parse_size, default=(640, 480), metavar="WIDTHxHEIGHT")
    ap.add_argument("--fourcc", default="MJPG", help="camera codec, e.g. MJPG; use none to skip")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--buffer-size", type=int, default=1)
    ap.add_argument("--threaded", dest="threaded", action="store_true", help="capture newest camera frame in background (default for cameras)")
    ap.add_argument("--no-threaded", dest="threaded", action="store_false", help="disable background camera capture")
    ap.set_defaults(threaded=None)

    ap.add_argument("--denoise", choices=("none", "gaussian", "median", "bilateral"), default="none")
    ap.add_argument("--ksize", type=int, default=3, help="kernel size for denoising filters")
    ap.add_argument("--threshold", choices=("adaptive", "otsu"), default="adaptive")
    ap.add_argument("--snapshots", default="snapshots", help="directory for saved snapshots")
    ap.add_argument("--timing", default="timing.json", help="write per-stage timing report here")
    ap.add_argument("--max-frames", type=int, default=None, help="optional frame limit for tests/benchmarks")
    return ap


def make_preprocessor(args):
    if args.denoise == "none" and args.ksize == 3 and args.threshold == "adaptive":
        return BasicPreprocessor()
    return ConfigurablePreprocessor(
        denoise=args.denoise,
        ksize=args.ksize,
        threshold=args.threshold,
    )


def main(argv=None):
    args = make_parser().parse_args(argv)
    fake = tuple(filter(None, args.fake.split(",")))
    if args.lang == "ar":
        words = load_arabic_words(args.words)
        if not words:
            raise ValueError(f"word list is empty: {args.words}")
        controller, renderer = build_arabic(args.words, preprocessor=make_preprocessor(args))
    else:
        words = load_words(args.words)
        controller, renderer = build(
            words,
            fake,
            args.truth,
            preprocessor=make_preprocessor(args),
        )
        
    controller.debug = args.debug
    if hasattr(controller.reader, "debug"):
        controller.reader.debug = args.debug

    threaded = args.threaded if args.threaded is not None else args.source.isdigit()
    fourcc = "" if args.fourcc.lower() in ("none", "off", "") else args.fourcc.upper()

    source = VideoSource(
        args.source,
        mirror=args.mirror,
        size=args.size,
        loop=args.loop or bool(fake),
        backend=args.backend,
        fourcc=fourcc,
        fps=args.fps,
        buffer_size=args.buffer_size,
        threaded=threaded,
    )

    print(f"Source: {source.describe()}")
    for warning in source.warnings:
        print(f"Camera warning: {warning}")
    print(f"Words loaded: {len(words)} | threaded capture: {threaded}")

    loop = LiveLoop(
        source,
        controller,
        renderer,
        show=True,
        hud=True,
        debug=args.debug,
        snapshot_dir=args.snapshots,
        timing_path=args.timing,
        max_frames=args.max_frames,
    )
    summary = loop.run()
    if summary.get("median_fps") is not None:
        print(f"Median FPS: {summary['median_fps']} | timing: {args.timing}")
    return summary


if __name__ == "__main__":
    main()

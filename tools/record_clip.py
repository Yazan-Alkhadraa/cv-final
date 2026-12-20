"""Record a replay clip from any source (camera, video, folder) for team-wide regression tests.

    python tools/record_clip.py --source 0 --out data/clips/rotating.mp4 --seconds 15 --mirror
Press q to stop early. The frames are saved after --mirror, exactly as the pipeline sees them.
"""
import argparse
import sys
import time
from pathlib import Path
import cv2
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ar_wordsearch.video.source import SourceError, VideoSource  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seconds", type=float, default=15)
    ap.add_argument("--fps", type=float, default=30)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--no-display", action="store_true")
    args = ap.parse_args()
    try:
        source = VideoSource(args.source, args.mirror)
    except SourceError as error:
        sys.exit(f"error: {error}")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    writer, start, count = None, time.perf_counter(), 0
    with source:
        for frame in source:
            if writer is None:
                h, w = frame.image.shape[:2]
                writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
                if not writer.isOpened():
                    sys.exit("error: cannot create the output video (mp4v codec missing?)")
            writer.write(frame.image)
            count += 1
            if not args.no_display:
                cv2.imshow("recording (q = stop)", frame.image)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if time.perf_counter() - start >= args.seconds:
                break
    if writer is not None:
        writer.release()
    print(f"wrote {count} frames to {args.out}")


if __name__ == "__main__":
    main()

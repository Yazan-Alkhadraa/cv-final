"""Owner: Student A.  python -m ar_wordsearch --source 0 --words words.txt"""

import argparse
import time
from collections import deque
import cv2
from .factory import build
from .video.source import VideoSource


def load_words(path):
    with open(path, encoding="utf-8-sig") as fh:
        return [line.strip().upper() for line in fh if line.strip()]


def main():
    ap = argparse.ArgumentParser(prog="ar_wordsearch")
    ap.add_argument(
        "--source", default="0", help="camera index, video file or image folder"
    )
    ap.add_argument("--words", required=True)
    ap.add_argument("--mirror", action="store_true")
    ap.add_argument("--debug", action="store_true")
    ap.add_argument("--fake", default="", help="dev only: detector,reader,searcher")
    ap.add_argument("--truth", help="dev only: ground-truth JSON used by --fake")
    args = ap.parse_args()

    fake = tuple(filter(None, args.fake.split(",")))
    controller, renderer = build(load_words(args.words), fake, args.truth)
    source = VideoSource(args.source, args.mirror, loop=bool(fake))
    times, paused, view = deque(maxlen=30), False, None
    cv2.namedWindow("AR Word Search", cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
    cv2.resizeWindow("AR Word Search", 960, 540)
    while True:
        if not paused:
            start = time.perf_counter()
            frame = source.read()
            if frame is None:
                break
            t_read = time.perf_counter()
            scene = controller.step(frame)
            t_step = time.perf_counter()
            fps = len(times) / sum(times) if times else 0.0
            view = renderer.render(frame.image, scene, fps)
            t_draw = time.perf_counter()
            if args.debug:
                text = (
                    f"read {1e3*(t_read-start):.0f} ms | process {1e3*(t_step-t_read):.0f} ms"
                    f" | draw {1e3*(t_draw-t_step):.0f} ms"
                )
                cv2.putText(
                    view,
                    text,
                    (12, view.shape[0] - 16),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 255),
                    2,
                )
        cv2.imshow("AR Word Search", view)
        key = cv2.waitKey(1) & 0xFF
        if not paused:
            times.append(time.perf_counter() - start)
        if key in (ord("q"), 27):
            break
        if key == ord("p"):
            paused = not paused
        if key == ord("s"):
            cv2.imwrite(f"snapshot_{frame.index:05d}.png", frame.image)
        if key == ord("r"):
            controller.reset()
    source.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

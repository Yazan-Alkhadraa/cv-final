"""T1 point 1: how fast is the loop itself, and where does the time go?   (headless: no window)

    python -m experiments.T1.loop_benchmark --source data/clips/rotating.mp4
Runs the live loop with (a) a do-nothing controller = the cost of reading + drawing only, and
(b) the current baseline controller (full detection every frame). Display cost is NOT included here:
measure that on your own screen with the normal command and read timing.json.
"""
import argparse
import json
from ar_wordsearch.app import LiveLoop
from ar_wordsearch.contracts import Scene, TrackState
from ar_wordsearch.factory import build
from ar_wordsearch.render.renderer import AROverlayRenderer
from ar_wordsearch.video.source import VideoSource


class NullController:
    def step(self, frame):
        return Scene(TrackState.SEARCH)

    def reset(self):
        pass


def run(source, name, controller, renderer, frames):
    loop = LiveLoop(VideoSource(source, loop=True), controller, renderer, show=False, timing_path=None,
                    max_frames=frames)
    summary = loop.run()
    summary.pop("source", None)
    print(f"{name:28s} median {summary['median_fps']:6.1f} FPS | slowest 5% {summary['slowest_5_percent_fps']:6.1f} | {summary['stage_median_ms']}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--frames", type=int, default=150)
    ap.add_argument("--out", default="experiments/T1/results/loop_benchmark.json")
    args = ap.parse_args()
    controller, renderer = build(["CAMERA"])
    result = {"reading_and_drawing_only": run(args.source, "reading + drawing only", NullController(), AROverlayRenderer(), args.frames),
              "baseline_pipeline": run(args.source, "baseline (detect every frame)", controller, renderer, args.frames)}
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=2)


if __name__ == "__main__":
    main()

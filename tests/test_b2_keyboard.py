
"""B2 keyboard integration tests without a camera."""

from types import SimpleNamespace

import numpy as np

from src.app import LiveLoop
from src.contracts import (
    CELL,
    MatchStatus,
    Scene,
    TrackState,
    WordMatch,
)
from src.render.freepath_renderer import FreePathRenderer


def make_loop():
    paths = (
        ((0, 0), (1, 1), (0, 2)),
        ((0, 0), (0, 1), (0, 2)),
    )

    scene = Scene(
        state=TrackState.TRACK,
        H_inv=np.eye(3, dtype=np.float32),
        rows=3,
        cols=3,
        matches=tuple(
            WordMatch("CAT", MatchStatus.FOUND, path)
            for path in paths
        ),
        result_version=1,
    )

    frame = SimpleNamespace(
        image=np.zeros(
            (3 * CELL, 3 * CELL, 3),
            dtype=np.uint8,
        ),
        index=0,
    )

    source = SimpleNamespace(
        describe=lambda: "Fake source",
        info=lambda: {},
    )

    controller = SimpleNamespace(
        reset=lambda: None,
    )

    renderer = FreePathRenderer()

    loop = LiveLoop(
        source,
        controller,
        renderer,
        show=False,
        hud=False,
        timing_path=None,
    )

    loop.frame = frame
    loop.scene = scene
    loop.view = renderer.render(
        frame.image, scene, 30.0
    )

    return loop


def test_n_changes_selected_path():
    loop = make_loop()

    before = loop.renderer._selected[0].cells

    assert loop.handle_key(ord("n"))

    after = loop.renderer._selected[0].cells

    assert after != before


def test_uppercase_n_changes_path():
    loop = make_loop()

    before = loop.renderer._selected[0].cells

    assert loop.handle_key(ord("N"))

    assert loop.renderer._selected[0].cells != before


def test_n_cycles_back_to_first_path():
    loop = make_loop()

    first = loop.renderer._selected[0].cells

    loop.handle_key(ord("n"))
    loop.handle_key(ord("n"))

    assert loop.renderer._selected[0].cells == first


def test_n_works_while_paused():
    loop = make_loop()

    loop.handle_key(ord("p"))
    assert loop.paused

    before = loop.renderer._selected[0].cells

    loop.handle_key(ord("n"))

    assert loop.renderer._selected[0].cells != before


def test_reset_clears_b2_selection():
    loop = make_loop()

    loop.handle_key(ord("n"))
    loop.handle_key(ord("r"))

    assert loop.renderer._selected == ()
    assert loop.renderer._indices == {}


def test_n_does_nothing_without_frame():
    loop = make_loop()

    loop.frame = None

    assert loop.handle_key(ord("n"))

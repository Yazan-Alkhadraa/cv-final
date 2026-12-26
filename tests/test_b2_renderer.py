
"""B2 renderer integration tests - no camera required."""

import numpy as np

from src.contracts import (
    CELL,
    MatchStatus,
    Scene,
    TrackState,
    WordMatch,
)
from src.render.renderer import AROverlayRenderer
from src.render.freepath_renderer import FreePathRenderer


PATH_A = ((0, 0), (1, 1), (0, 2))
PATH_B = ((0, 0), (0, 1), (0, 2))


def make_scene(paths, version=1):
    matches = tuple(
        WordMatch("CAT", MatchStatus.FOUND, path)
        for path in paths
    )

    return Scene(
        state=TrackState.TRACK,
        H_inv=np.eye(3, dtype=np.float32),
        rows=3,
        cols=3,
        matches=matches,
        result_version=version,
    )


def render_scene(renderer, scene):
    frame = np.zeros(
        (3 * CELL, 3 * CELL, 3),
        dtype=np.uint8,
    )
    return renderer.render(frame, scene, 30.0)


def selected_path(renderer):
    return renderer._selected[0].cells


def test_bent_path_overlay():
    renderer = FreePathRenderer()
    scene = make_scene([PATH_A])

    image = render_scene(renderer, scene)

    assert image.ndim == 3
    assert image.shape[1] == 3 * CELL
    assert image.shape[0] > 3 * CELL

    overlay = renderer._build_overlay(scene)

    assert overlay.shape == (
        3 * CELL,
        3 * CELL,
        4,
    )

    # The middle cell must contain the bent path.
    middle = overlay[
        CELL:2 * CELL,
        CELL:2 * CELL,
        3,
    ]

    assert np.any(middle > 0)


def test_next_path():
    renderer = FreePathRenderer()
    scene = make_scene([PATH_A, PATH_B])

    render_scene(renderer, scene)

    first = selected_path(renderer)

    assert renderer.next_path()

    second = selected_path(renderer)

    assert second != first

    assert renderer.next_path()
    assert selected_path(renderer) == first


def test_selection_survives_new_result_version():
    renderer = FreePathRenderer()
    scene = make_scene([PATH_A, PATH_B])

    render_scene(renderer, scene)
    renderer.next_path()

    selected = selected_path(renderer)

    updated = make_scene(
        [PATH_B, PATH_A],
        version=2,
    )

    render_scene(renderer, updated)

    assert selected_path(renderer) == selected


def test_missing_selected_path_falls_back():
    renderer = FreePathRenderer()
    scene = make_scene([PATH_A, PATH_B])

    render_scene(renderer, scene)
    renderer.next_path()

    selected = selected_path(renderer)

    remaining = (
        PATH_B if selected == PATH_A else PATH_A
    )

    updated = make_scene(
        [remaining],
        version=3,
    )

    render_scene(renderer, updated)

    assert selected_path(renderer) == remaining
    assert not renderer.next_path()


def test_reset_clears_selection():
    renderer = FreePathRenderer()
    scene = make_scene([PATH_A, PATH_B])

    render_scene(renderer, scene)
    renderer.next_path()

    renderer.reset()

    assert renderer._selected == ()
    assert renderer._groups == {}
    assert renderer._indices == {}


def test_original_renderer_unchanged():
    original = AROverlayRenderer()
    freepath = FreePathRenderer()

    assert type(original) is AROverlayRenderer
    assert isinstance(freepath, AROverlayRenderer)

    assert not hasattr(original, "next_path")
    assert hasattr(freepath, "next_path")

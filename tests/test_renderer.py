
import numpy as np

from src.contracts import Scene, TrackState, MatchStatus, WordMatch, CELL
from src.render.renderer import AROverlayRenderer


def make_scene(matches, version=1, occluded=None):
    return Scene(
        state=TrackState.TRACK,
        H_inv=np.eye(3, dtype=np.float32),
        rows=2,
        cols=2,
        matches=tuple(matches),
        occluded=occluded,
        result_version=version,
    )


def test_found_word_is_projected():
    renderer = AROverlayRenderer()
    image = np.full((2 * CELL, 2 * CELL, 3), 255, dtype=np.uint8)

    scene = make_scene([
        WordMatch(
            "TEST",
            MatchStatus.FOUND,
            ((0, 0), (0, 1)),
        )
    ])

    original = image.copy()
    output = renderer.render(image, scene, 30.0)

    # The camera frame stays full width; the status strip is appended below it.
    assert output.shape[1] == image.shape[1]
    assert output.shape[0] > image.shape[0]
    assert not np.array_equal(output[:image.shape[0]], original)
    assert np.array_equal(image, original)


def test_not_found_word_has_no_overlay_line():
    renderer = AROverlayRenderer()

    scene = make_scene([
        WordMatch("TEST", MatchStatus.NOT_FOUND)
    ])

    overlay = renderer._get_overlay(scene)

    assert np.count_nonzero(overlay[:, :, 3]) == 0


def test_occluded_cell_is_hidden():
    renderer = AROverlayRenderer()

    scene = make_scene(
        [
            WordMatch(
                "TEST",
                MatchStatus.FOUND,
                ((0, 0), (0, 1)),
            )
        ],
        occluded=np.array([
            [False, True],
            [False, False],
        ]),
    )

    overlay = renderer._get_overlay(scene)
    result = renderer._apply_occlusion(overlay, scene.occluded)

    # Center of the second cell must be transparent.
    assert result[CELL // 2, CELL + CELL // 2, 3] == 0

    # First cell must still contain the word overlay.
    assert result[CELL // 2, CELL // 2, 3] > 0


def test_overlay_cache_updates_when_version_changes():
    renderer = AROverlayRenderer()

    matches = [
        WordMatch(
            "TEST",
            MatchStatus.FOUND,
            ((0, 0), (0, 1)),
        )
    ]

    scene1 = make_scene(matches, version=1)
    first = renderer._get_overlay(scene1)

    scene2 = make_scene(matches, version=2)
    second = renderer._get_overlay(scene2)

    assert first is not second


def test_status_bar_is_drawn():
    renderer = AROverlayRenderer()

    image = np.full((200, 200, 3), 255, dtype=np.uint8)

    scene = make_scene([
        WordMatch(
            "TEST",
            MatchStatus.FOUND,
            ((0, 0), (0, 1)),
        )
    ])

    output = renderer.render(image, scene, 30.0)

    # Status data lives in its own strip below the untouched camera area.
    assert output.shape[1] == 200 and output.shape[0] > 200
    assert np.array_equal(output[150:200], image[150:200])
    panel = output[200:]
    assert panel.shape[0] >= 66
    assert tuple(panel[0, 0]) == (25, 25, 25) and panel.max() > 25

def test_occlusion_is_applied_to_final_render():
    renderer = AROverlayRenderer()

    image = np.full(
        (2 * CELL, 2 * CELL, 3),
        255,
        dtype=np.uint8,
    )

    scene = make_scene(
        [
            WordMatch(
                "TEST",
                MatchStatus.FOUND,
                ((0, 0), (0, 1)),
            )
        ],
        occluded=np.array([
            [False, True],
            [False, False],
        ]),
    )

    output = renderer.render(image, scene, 30.0)

    # The unoccluded first cell should contain overlay pixels.
    assert not np.array_equal(
        output[CELL // 2, CELL // 2],
        image[CELL // 2, CELL // 2],
    )

    # The occluded second cell center should remain unchanged.
    assert np.array_equal(
        output[CELL // 2, CELL + CELL // 2],
        image[CELL // 2, CELL + CELL // 2],
    )

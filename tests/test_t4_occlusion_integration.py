
import cv2
import numpy as np

from src.contracts import TrackState
from test_t4_robustness import setup_controller, feed


def test_occlusion_integration():

    controller, truth, image = setup_controller()

    # Establish a clean reference.
    scene = feed(controller, image, 30)

    assert scene.state == TrackState.TRACK
    assert scene.occluded is not None
    assert not scene.occluded.any()

    print("\nCLEAN GRID: OK")

    old_version = scene.result_version
    old_matches = scene.matches
    old_searches = controller.search_count

    # Cover the first cell.
    covered = image.copy()

    cv2.rectangle(
        covered,
        (105, 105),
        (195, 195),
        (130, 130, 130),
        -1
    )

    scene = feed(controller, covered, 30)

    assert scene.state == TrackState.TRACK
    assert scene.occluded is not None
    assert scene.occluded.shape == (3, 3)
    assert scene.occluded[0, 0]

    print("\nSCENE OCCLUSION MASK:")

    print(scene.occluded.astype(int))

    print("OCCLUSION INTEGRATION: OK")

    # Check that reading is blocked.
    old_reads = controller.read_count

    scene = feed(controller, covered, 30)

    assert controller.read_count == old_reads
    assert controller.search_count == old_searches
    assert scene.result_version == old_version
    assert scene.matches == old_matches

    print("READ PROTECTION: OK")
    print("PREVIOUS RESULTS PRESERVED: OK")

    # Remove the occlusion.
    scene = feed(controller, image, 30)

    assert scene.state == TrackState.TRACK
    assert scene.occluded is not None
    assert not scene.occluded.any()

    print("\nRESTORED MASK:")

    print(scene.occluded.astype(int))

    print("OCCLUSION RECOVERY: OK")

    assert controller.read_count > old_reads
    assert controller.search_count == old_searches

    print("READING RESUMED: OK")
    print("NO UNNECESSARY SEARCH: OK")


if __name__ == "__main__":

    test_occlusion_integration()

    print("\nALL INTEGRATION TESTS PASSED")

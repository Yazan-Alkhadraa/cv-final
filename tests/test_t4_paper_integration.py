
import cv2
import numpy as np

from src.contracts import TrackState, MatchStatus

from test_t4_robustness import (
    setup_controller,
    feed
)


def test_paper_replacement_integration():

    controller, truth, image = setup_controller()

    scene = feed(controller, image, 30)

    assert scene.state == TrackState.TRACK

    assert len(scene.matches) == 3

    old_version = scene.result_version
    old_searches = controller.search_count
    old_detections = controller.detection_count

    print("\nFIRST PAPER: OK")

    # Replace the grid letters.

    new_letters = [
        ["P", "E", "N"],
        ["B", "O", "X"],
        ["K", "E", "Y"]
    ]

    truth["letters"] = new_letters

    truth["placed"] = {
        "PEN": [[0, 0], [0, 1], [0, 2]],
        "BOX": [[1, 0], [1, 1], [1, 2]],
        "KEY": [[2, 0], [2, 1], [2, 2]]
    }

    new_image = image.copy()

    for row in range(3):

        for col in range(3):

            x = 100 + col * 100
            y = 100 + row * 100

            cv2.rectangle(
                new_image,
                (x + 5, y + 5),
                (x + 95, y + 95),
                (255, 255, 255),
                -1
            )

            cv2.putText(
                new_image,
                new_letters[row][col],
                (x + 30, y + 65),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.5,
                (0, 0, 0),
                3
            )

    states = []
    cleared = False

    for _ in range(100):

        scene = feed(
            controller,
            new_image
        )

        states.append(scene.state.name)

        if scene.state in (
            TrackState.SEARCH,
            TrackState.LOST
        ):

            assert not scene.matches
            cleared = True

    print("\nStates:")

    transitions = []

    for state in states:

        if not transitions or state != transitions[-1]:

            transitions.append(state)

    print(" -> ".join(transitions))

    assert cleared

    assert controller.detection_count > old_detections

    assert scene.state == TrackState.TRACK

    assert controller.search_count > old_searches

    assert scene.result_version > old_version

    assert all(
        match.status == MatchStatus.NOT_FOUND
        for match in scene.matches
    )

    print("\nOLD RESULTS CLEARED: OK")
    print("NEW PAPER DETECTED: OK")
    print("NEW PAPER READ: OK")
    print("NEW RESULTS PUBLISHED: OK")

    print(
        "Paper replacements:",
        controller.paper_replacement_count
    )

    print(
        "Full detections:",
        controller.detection_count
    )

    print(
        "Word searches:",
        controller.search_count
    )

    print(
        "Result version:",
        scene.result_version
    )


if __name__ == "__main__":

    test_paper_replacement_integration()

    print("\nPAPER INTEGRATION TEST PASSED")

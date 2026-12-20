
from src.contracts import TrackState
from src.tracking.state_machine import StateMachine


def test_state_transitions():

    sm = StateMachine(stable_frames=10)

    assert sm.state == TrackState.SEARCH
    print("SEARCH: OK")

    sm.update(paper_found=True)

    assert sm.state == TrackState.LOCK
    print("LOCK: OK")

    for _ in range(10):

        sm.update(
            paper_found=True,
            tracking_ok=True,
            stable=True,
            blurry=False
        )

    assert sm.state == TrackState.READ
    print("READ: OK")

    sm.update(
        tracking_ok=True,
        stable=True,
        blurry=False,
        reading_done=True
    )

    assert sm.state == TrackState.TRACK
    print("TRACK: OK")

    sm.update(tracking_ok=False)

    assert sm.state == TrackState.LOST
    print("LOST: OK")

    sm.update()

    assert sm.state == TrackState.SEARCH
    print("RETURN TO SEARCH: OK")


def test_blur_prevents_reading():

    sm = StateMachine(stable_frames=10)

    sm.update(paper_found=True)

    for _ in range(20):

        sm.update(
            tracking_ok=True,
            stable=True,
            blurry=True
        )

    assert sm.state == TrackState.LOCK
    print("BLUR PROTECTION: OK")


def test_matrix_change():

    sm = StateMachine()

    sm.state = TrackState.TRACK

    sm.update(
        tracking_ok=True,
        matrix_changed=True
    )

    assert sm.state == TrackState.LOCK
    print("MATRIX CHANGE: OK")


if __name__ == "__main__":

    test_state_transitions()
    test_blur_prevents_reading()
    test_matrix_change()

    print("\nALL STATE MACHINE TESTS PASSED")

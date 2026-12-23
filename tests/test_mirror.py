
import cv2
import numpy as np

from src.video.source import VideoSource


def test_mirror_flips_image_horizontally(tmp_path):
    # Create an asymmetric test image.
    image = np.zeros((40, 60, 3), dtype=np.uint8)

    image[:, :20] = (255, 0, 0)
    image[:, 40:] = (0, 0, 255)

    image_path = tmp_path / "mirror_test.png"
    assert cv2.imwrite(str(image_path), image)

    # Read without mirror.
    normal_source = VideoSource(str(image_path), mirror=False)
    normal_frame = normal_source.read()
    normal_source.release()

    # Read with mirror.
    mirror_source = VideoSource(str(image_path), mirror=True)
    mirror_frame = mirror_source.read()
    mirror_source.release()

    assert normal_frame is not None
    assert mirror_frame is not None

    expected = cv2.flip(normal_frame.image, 1)

    # The mirrored image must exactly match one horizontal flip.
    assert np.array_equal(mirror_frame.image, expected)

    # It must not be identical to the original asymmetric image.
    assert not np.array_equal(mirror_frame.image, normal_frame.image)

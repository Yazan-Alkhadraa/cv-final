import numpy as np
from ar_wordsearch.contracts import warped_to_cell_maps


def test_rotation_mapping_points_at_the_same_cell():
    original = np.arange(9 * 12).reshape(9, 12)
    for k in range(4):
        rotated = np.rot90(original, k)
        for upright, detector in warped_to_cell_maps(9, 12, k).items():
            assert rotated[upright] == original[detector]

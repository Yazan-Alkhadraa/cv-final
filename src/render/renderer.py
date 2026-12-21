"""T5 (Student E). Baseline: grid outline and state only. Keep the class name."""
import cv2
import numpy as np
from ..contracts import CELL


class AROverlayRenderer:
    def render(self, bgr, scene, fps):
        out = bgr.copy()
        if scene.H_inv is not None:
            w, h = scene.cols * CELL, scene.rows * CELL
            quad = np.float32([[0, 0], [w, 0], [w, h], [0, h]]).reshape(-1, 1, 2)
            quad = cv2.perspectiveTransform(quad, scene.H_inv)
            cv2.polylines(out, [np.int32(quad)], True, (0, 200, 0), 2)
        cv2.putText(out, f"{scene.state.name}  {scene.rows}x{scene.cols}  FPS {fps:.1f}",
                    (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return out

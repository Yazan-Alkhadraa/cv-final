
import cv2
from flask import Flask, Response
import sys

app = Flask(__name__)

# Camera index passed from command line
camera_index = int(sys.argv[1]) if len(sys.argv) > 1 else 0

camera = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)

if not camera.isOpened():
    raise RuntimeError(
        f"Cannot open camera index {camera_index}. "
        "Check the Iriun camera index."
    )

camera.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
camera.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

def generate_frames():
    while True:
        success, frame = camera.read()

        if not success:
            continue

        success, buffer = cv2.imencode(
            ".jpg",
            frame,
            [cv2.IMWRITE_JPEG_QUALITY, 80]
        )

        if not success:
            continue

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n"
            + buffer.tobytes()
            + b"\r\n"
        )

@app.route("/")
def home():
    return "Iriun camera server is running"

@app.route("/video_feed")
def video_feed():
    return Response(
        generate_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )

if __name__ == "__main__":
    print("Streaming at http://0.0.0.0:5000/video_feed")
    app.run(host="0.0.0.0", port=5000, threaded=True)

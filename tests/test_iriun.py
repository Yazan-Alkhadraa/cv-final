import cv2

for i in range(5):
    cap = cv2.VideoCapture(i, cv2.CAP_DSHOW)

    if cap.isOpened():
        ok, frame = cap.read()
        print(f"Camera {i}: opened, frame received={ok}")

        if ok:
            cv2.imshow(f"Camera {i}", frame)
            cv2.waitKey(2000)

        cap.release()

cv2.destroyAllWindows()
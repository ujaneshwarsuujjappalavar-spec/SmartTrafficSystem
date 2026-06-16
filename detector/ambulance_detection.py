from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

while True:

    success, frame = cap.read()

    if not success:
        break

    results = model(frame)

    ambulance_detected = False

    # For demo:
    # Press A key to simulate ambulance detection

    key = cv2.waitKey(1)

    if key == ord('a'):
        ambulance_detected = True

    frame = results[0].plot()

    if ambulance_detected:

        cv2.putText(
            frame,
            "AMBULANCE DETECTED",
            (20, 50),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 0, 255),
            3
        )

        cv2.putText(
            frame,
            "SIGNAL = GREEN",
            (20, 100),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0),
            3
        )

    cv2.imshow(
        "Ambulance Detection System",
        frame
    )

    if key == 27:
        break

cap.release()
cv2.destroyAllWindows()
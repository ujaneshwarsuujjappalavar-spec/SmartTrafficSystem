from ultralytics import YOLO
import cv2

model = YOLO("yolov8n.pt")

cap = cv2.VideoCapture(0)

vehicle_classes = [2, 3, 5, 7]  # car, motorcycle, bus, truck

while True:

    success, frame = cap.read()

    if not success:
        break

    results = model(frame)

    vehicle_count = 0

    for result in results:
        for box in result.boxes:

            cls = int(box.cls[0])

            if cls in vehicle_classes:
                vehicle_count += 1

    if vehicle_count > 15:
        density = "HIGH"
        signal = "GREEN 60 sec"

    elif vehicle_count > 5:
        density = "MEDIUM"
        signal = "GREEN 40 sec"

    else:
        density = "LOW"
        signal = "GREEN 20 sec"

    frame = results[0].plot()

    cv2.putText(
        frame,
        f"Vehicles: {vehicle_count}",
        (20, 40),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 0),
        2
    )

    cv2.putText(
        frame,
        f"Density: {density}",
        (20, 80),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (0, 255, 255),
        2
    )

    cv2.putText(
        frame,
        f"Signal: {signal}",
        (20, 120),
        cv2.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2
    )

    cv2.imshow(
        "Smart Traffic Management",
        frame
    )

    if cv2.waitKey(1) == 27:
        break

cap.release()
cv2.destroyAllWindows()
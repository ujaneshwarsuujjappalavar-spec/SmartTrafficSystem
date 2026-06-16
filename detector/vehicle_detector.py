import cv2
from ultralytics import YOLO
import time

# IMPORTANT FIX FOR WINDOWS CAMERA
camera = cv2.VideoCapture(0, cv2.CAP_DSHOW)

# OR USE VIDEO FILE (uncomment if needed)
# camera = cv2.VideoCapture("videos/traffic.mp4", cv2.CAP_FFMPEG)

model = YOLO("yolov8n.pt")

latest_data = {
    "total": 0,
    "cars": 0,
    "bikes": 0,
    "trucks": 0,
    "buses": 0,
    "signal": "WAITING",
    "density": "LOW",
    "ambulance": "NOT DETECTED"
}

def run_detection():
    global latest_data

    while True:
        ret, frame = camera.read()

        if not ret:
            print("❌ Camera frame not received")
            continue

        results = model.predict(frame, verbose=False)

        cars = bikes = trucks = buses = 0

        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])

                if conf < 0.4:
                    continue

                # COCO classes
                if cls == 2:
                    cars += 1
                elif cls == 3:
                    bikes += 1
                elif cls == 5:
                    buses += 1
                elif cls == 7:
                    trucks += 1

        total = cars + bikes + trucks + buses

        # 🚦 SIGNAL LOGIC
        if total > 15:
            signal = "RED"
            density = "HIGH"
        elif total > 5:
            signal = "ORANGE"
            density = "MEDIUM"
        else:
            signal = "GREEN"
            density = "LOW"

        latest_data = {
            "total": total,
            "cars": cars,
            "bikes": bikes,
            "trucks": trucks,
            "buses": buses,
            "signal": signal,
            "density": density,
            "ambulance": "NOT DETECTED"
        }

        print(latest_data)

        time.sleep(0.1)
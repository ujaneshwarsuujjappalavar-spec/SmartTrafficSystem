from flask import Flask, render_template, Response, jsonify
import cv2
from ultralytics import YOLO
from datetime import datetime

app = Flask(__name__)

# =========================
# LOAD YOLO MODEL
# =========================
print("Loading YOLO model...")
model = YOLO("yolov8n.pt")
print("YOLO loaded")

# =========================
# CAMERA (0 = webcam)
# =========================
camera = cv2.VideoCapture(0)

# =========================
# GLOBAL DATA
# =========================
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

history = []   # for graph


# =========================
# VIDEO PROCESSING
# =========================
def generate_frames():
    global latest_data, history

    while True:
        success, frame = camera.read()
        if not success:
            continue

        frame = cv2.resize(frame, (640, 480))

        results = model(frame, verbose=False)

        cars = bikes = trucks = buses = 0

        # =========================
        # DETECTION FIX
        # =========================
        for r in results:
            for box in r.boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])

                if conf < 0.3:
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

        # =========================
        # SIGNAL LOGIC
        # =========================
        if total > 15:
            signal = "RED"
            density = "HIGH"
        elif total > 5:
            signal = "ORANGE"
            density = "MEDIUM"
        else:
            signal = "GREEN"
            density = "LOW"

        # =========================
        # UPDATE DASHBOARD DATA
        # =========================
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

        # =========================
        # STORE FOR CHART
        # =========================
        history.append({
            "time": datetime.now().strftime("%H:%M:%S"),
            "total": total
        })

        if len(history) > 20:
            history.pop(0)

        # =========================
        # DRAW FRAME
        # =========================
        frame = results[0].plot()

        _, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')


# =========================
# ROUTES
# =========================
@app.route("/")
def home():
    return render_template("index.html")


@app.route("/video")
def video():
    return Response(generate_frames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route("/data")
def data():
    return jsonify(latest_data)


@app.route("/chart-data")
def chart_data():
    return jsonify({
        "time": [h["time"] for h in history],
        "total": [h["total"] for h in history]
    })


# =========================
# RUN APP
# =========================
if __name__ == "__main__":
    print("🚦 Smart Traffic System Running...")
    app.run(debug=True)
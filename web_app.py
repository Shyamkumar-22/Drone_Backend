from flask import Flask, render_template, Response
import cv2
from deepface import DeepFace
from datetime import datetime
import threading, time

app = Flask(__name__)
cap = cv2.VideoCapture(0)
database_path = "database"

# control detection frequency (seconds)
DETECTION_INTERVAL = 1.0
last_detection = 0

# storage for frames produced by background thread
latest_frame = None
latest_infrared = None

# variables for last detected identity
current_name = "UNKNOWN"
current_color = (0,255,0)


def annotate(frame, name, date_time, color):
    cv2.putText(frame, name, (30, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, color, 2)
    cv2.putText(frame, date_time, (30, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)


def get_identification(frame):
    try:
        result = DeepFace.find(
            img_path=frame,
            db_path=database_path,
            model_name="ArcFace",
            detector_backend="opencv",
            enforce_detection=False,
        )
        if len(result[0]) > 0:
            identity = result[0]["identity"][0]
            name = identity.split("\\")[-2]
            color = (0, 0, 255)
        else:
            name = "UNKNOWN"
            color = (0, 255, 0)
    except Exception:
        name = "UNKNOWN"
        color = (0, 255, 0)
    return name, color


def generate_frames():
    # stream latest_frame produced by background worker
    global latest_frame
    while True:
        if latest_frame is not None:
            ret2, buffer = cv2.imencode('.jpg', latest_frame)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.03)


def generate_infrared():
    global latest_infrared
    while True:
        if latest_infrared is not None:
            ret2, buffer = cv2.imencode('.jpg', latest_infrared)
            frame_bytes = buffer.tobytes()
            yield (b'--frame\r\n' b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
        time.sleep(0.03)


@app.route("/")
def index():
    return render_template('index.html')


@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')


@app.route('/infrared_feed')
def infrared_feed():
    return Response(generate_infrared(), mimetype='multipart/x-mixed-replace; boundary=frame')


def camera_worker():
    global last_detection, latest_frame, latest_infrared, current_name, current_color
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        now_time = time.time()
        if now_time - last_detection >= DETECTION_INTERVAL:
            start = datetime.now()
            current_name, current_color = get_identification(frame)
            duration = (datetime.now() - start).total_seconds()
            print(f"detection duration {duration} seconds")
            last_detection = now_time
        now = datetime.now().strftime("%d-%m-%Y %H:%M:%S")
        annotated = frame.copy()
        annotate(annotated, current_name, now, current_color)
        latest_frame = annotated
        infrared = cv2.cvtColor(annotated, cv2.COLOR_BGR2GRAY)
        infrared = cv2.applyColorMap(infrared, cv2.COLORMAP_JET)
        annotate(infrared, current_name, now, current_color)
        latest_infrared = infrared
        time.sleep(0.01)

if __name__ == '__main__':
    # start background thread before launching app
    t = threading.Thread(target=camera_worker, daemon=True)
    t.start()
    app.run(host='0.0.0.0', port=5000, debug=True)

"""
FACE LOGIN DEMO
===============
Two-factor login:
  Factor 1 (who you are):  face recognition with OpenCV
  Factor 2 (what you have): a 6-digit security code sent to your phone

How it works:
  1. A background thread reads the camera and finds faces (YuNet model).
  2. ENROLL: the face is turned into 128 numbers (SFace model) and saved with a name + phone.
  3. LOGIN:  a new face is compared with the saved one (cosine similarity).
             If it matches, the server checks the risk:
               near home (from the phone app's GPS) -> low risk  -> logged in
               far away or unknown location          -> high risk -> a code is sent to the phone
  4. The user types the code on the website. Correct code = logged in.

You see the camera in two places:
  - an OpenCV window on this computer (set SHOW_WINDOW=0 to turn it off)
  - the website at http://<this-computer's-IP>:5000 (works from a phone on the same WiFi)

Run:  python app.py
"""

import os
import json
import time
import base64
import secrets
import socket
import threading
import urllib.request
import urllib.parse

import cv2
import numpy as np
from flask import Flask, Response, jsonify, request, render_template


# =====================================================================
# SECRETS FROM .env
# Passwords and API keys go in a file named .env (never in the code),
# and .gitignore keeps that file off GitHub. See .env.example.
# =====================================================================
if os.path.exists(".env"):
    for line in open(".env"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip())


# =====================================================================
# SETTINGS
# =====================================================================
MODEL_DIR = "models"
DET_MODEL = os.path.join(MODEL_DIR, "face_detection_yunet_2023mar.onnx")
REC_MODEL = os.path.join(MODEL_DIR, "face_recognition_sface_2021dec.onnx")

# The two AI models come from OpenCV's official model zoo on GitHub.
# They download automatically the first time you run the app (about 40 MB total).
DET_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx"
REC_URL = "https://github.com/opencv/opencv_zoo/raw/main/models/face_recognition_sface/face_recognition_sface_2021dec.onnx"

DB_FILE = "faces.json"          # enrolled people are saved here
MATCH_THRESHOLD = 0.363         # cosine similarity >= this means "same person" (OpenCV's recommended value)
CODE_LIFETIME = 300             # security code expires after 300 seconds (5 minutes)
MAX_TRIES = 5                   # wrong code 5 times = must start over
HOME_RADIUS_M = 500             # within 500 m of home = low risk (face only, no code)

# How the code is sent. Choose with an environment variable:
#   console : print the code in this terminal (free, good for class)
#   twilio  : real SMS text message (needs a Twilio account)
#   ntfy    : free push notification to the ntfy phone app
SEND_MODE = os.environ.get("SEND_MODE", "console")
# Show OpenCV windows only if the setting is 1 AND there is a screen (no screen over SSH)
HAS_SCREEN = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
SHOW_WINDOW = os.environ.get("SHOW_WINDOW", "1") == "1" and HAS_SCREEN


# =====================================================================
# STEP 0: DOWNLOAD THE MODELS (only the first time)
# =====================================================================
def download_models():
    os.makedirs(MODEL_DIR, exist_ok=True)
    for path, url in [(DET_MODEL, DET_URL), (REC_MODEL, REC_URL)]:
        if not os.path.exists(path):
            print("Downloading", os.path.basename(path), "...")
            urllib.request.urlretrieve(url, path)
        # A real model is several MB. A tiny file means the download went wrong.
        if os.path.getsize(path) < 100_000:
            os.remove(path)
            raise SystemExit("Model download failed: " + path + "\nDownload it by hand from:\n" + url)


download_models()

# YuNet finds faces: returns a box + 5 points (eyes, nose, mouth corners) for each face
detector = cv2.FaceDetectorYN.create(DET_MODEL, "", (640, 480), 0.9, 0.3, 5000)
# SFace turns one face into 128 numbers (a "feature vector")
recognizer = cv2.FaceRecognizerSF.create(REC_MODEL, "")
rec_lock = threading.Lock()     # only one web request may use the recognizer at a time


# =====================================================================
# CAMERA: Raspberry Pi camera if available, otherwise a USB/laptop webcam
# =====================================================================
class Camera:
    def __init__(self):
        self.picam = None
        self.cap = None
        try:
            from picamera2 import Picamera2
            self.picam = Picamera2()
            # "RGB888" in picamera2 gives pixels in BGR order, which is what OpenCV expects
            config = self.picam.create_preview_configuration(main={"size": (640, 480), "format": "RGB888"})
            self.picam.configure(config)
            self.picam.start()
            print("Using the Raspberry Pi camera")
        except Exception:
            self.picam = None
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                raise SystemExit("No camera found. Check the cable, or plug in a USB webcam.")
            print("Using a USB / built-in webcam")

    def read(self):
        if self.picam:
            return self.picam.capture_array()
        ok, frame = self.cap.read()
        return frame if ok else None


camera = Camera()


# =====================================================================
# FACE FUNCTIONS
# =====================================================================
def find_face(frame):
    """Return the biggest face in the frame, or None."""
    h, w = frame.shape[:2]
    detector.setInputSize((w, h))
    _, faces = detector.detect(frame)
    if faces is None:
        return None
    # each face row: x, y, w, h, 10 landmark numbers, score -> pick the largest box
    return max(faces, key=lambda f: f[2] * f[3])


def face_feature(frame, face):
    """Line the face up straight (using the eye/nose points), then make 128 numbers."""
    with rec_lock:
        aligned = recognizer.alignCrop(frame, face)
        return recognizer.feature(aligned)


def similarity(f1, f2):
    """Cosine similarity: 1.0 = identical, around 0 = unrelated. Higher = more alike."""
    with rec_lock:
        return recognizer.match(f1, f2, cv2.FaceRecognizerSF_FR_COSINE)


def draw(frame, face):
    """Return a copy of the frame with a box around the face."""
    out = frame.copy()
    if face is not None:
        x, y, w, h = [int(v) for v in face[:4]]
        cv2.rectangle(out, (x, y), (x + w, y + h), (0, 200, 0), 2)
        cv2.putText(out, "face", (x, y - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
    else:
        cv2.putText(out, "no face", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return out


# The camera thread keeps the newest frame and face here. Other parts read from it.
lock = threading.Lock()
latest = {"frame": None, "face": None}


def capture_loop():
    while True:
        frame = camera.read()
        if frame is None:
            time.sleep(0.05)
            continue
        face = find_face(frame)
        with lock:
            latest["frame"] = frame
            latest["face"] = face


def current_face_feature():
    """Take the newest frame and return its 128 numbers, or None if no face."""
    with lock:
        frame, face = latest["frame"], latest["face"]
    if frame is None or face is None:
        return None
    return face_feature(frame, face)


# =====================================================================
# SAVING ENROLLED PEOPLE
# Saved as JSON: [{"name": "Amy", "phone": "+19515551234", "features": [[128 numbers], ...]}]
# =====================================================================
def load_db():
    try:
        with open(DB_FILE) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def save_db(db):
    with open(DB_FILE, "w") as f:
        json.dump(db, f)


def find_person(db, name):
    return next((p for p in db if p["name"].lower() == name.lower()), None)


def form():
    """Read data from the request. The website sends JSON; App Inventor sends form data."""
    return request.get_json(silent=True) or request.form


def get_location(data):
    """Return (lat, lon) from the request, or None. 0,0 means the phone has no GPS fix."""
    try:
        lat, lon = float(data.get("lat", 0)), float(data.get("lon", 0))
    except (TypeError, ValueError):
        return None
    return None if lat == 0 and lon == 0 else (lat, lon)


def distance_m(a, b):
    """Haversine formula: distance in meters between two (lat, lon) points on Earth."""
    import math
    lat1, lon1, lat2, lon2 = map(math.radians, [a[0], a[1], b[0], b[1]])
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371000 * math.asin(math.sqrt(h))


# =====================================================================
# SENDING THE SECURITY CODE
# =====================================================================
def send_code(phone, code):
    message = f"Your Face Login code is {code}. It expires in 5 minutes."

    if SEND_MODE == "twilio":
        # Real SMS. Set TWILIO_SID, TWILIO_TOKEN and TWILIO_FROM (your Twilio phone number).
        sid = os.environ["TWILIO_SID"]
        token = os.environ["TWILIO_TOKEN"]
        url = f"https://api.twilio.com/2010-04-01/Accounts/{sid}/Messages.json"
        data = urllib.parse.urlencode({"From": os.environ["TWILIO_FROM"], "To": phone, "Body": message}).encode()
        req = urllib.request.Request(url, data=data, method="POST")
        req.add_header("Authorization", "Basic " + base64.b64encode(f"{sid}:{token}".encode()).decode())
        urllib.request.urlopen(req, timeout=15)

    elif SEND_MODE == "ntfy":
        # Free push notification. Install the "ntfy" app and subscribe to your NTFY_TOPIC.
        topic = os.environ["NTFY_TOPIC"]
        req = urllib.request.Request(f"https://ntfy.sh/{topic}", data=message.encode(), method="POST")
        urllib.request.urlopen(req, timeout=15)

    else:
        # Classroom mode: the "phone" is this terminal
        print("\n==============================")
        print(f" SECURITY CODE for {phone}: {code}")
        print("==============================\n")


def mask(phone):
    """Show only the last 4 digits, like real websites do."""
    return "***-***-" + phone[-4:]


# Codes waiting to be typed in: {name: {"code": "123456", "expires": time, "tries": 0}}
pending = {}


# =====================================================================
# FINDING OUR IP ADDRESS + SHOWING IT AS A QR CODE
# The phone app scans this QR code, so nobody has to type the IP address.
# =====================================================================
def lan_ip():
    """Find this computer's address on the WiFi network, e.g. 192.168.1.20"""
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        # "Connecting" a UDP socket sends no data. It only makes the computer pick
        # which network card it would use, and that card's address is our IP.
        s.connect(("8.8.8.8", 80))
        return s.getsockname()[0]
    except OSError:
        return "127.0.0.1"   # no network
    finally:
        s.close()


def make_qr(text):
    """Turn text into a QR code picture, using OpenCV's built-in QR encoder."""
    qr = cv2.QRCodeEncoder.create().encode(text)       # tiny: 1 pixel per square
    qr = cv2.resize(qr, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)  # make each square 8x8
    # A QR code needs a white "quiet zone" around it, or scanners can't find it
    qr = cv2.copyMakeBorder(qr, 32, 64, 32, 32, cv2.BORDER_CONSTANT, value=255)
    cv2.putText(qr, text, (32, qr.shape[0] - 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, 0, 2)
    return qr


# =====================================================================
# THE WEBSITE (Flask)
# =====================================================================
app = Flask(__name__)


@app.route("/")
def index():
    return render_template("index.html", send_mode=SEND_MODE)


def mjpeg_stream():
    """Send camera frames to the browser one after another (like a flip book)."""
    while True:
        with lock:
            frame, face = latest["frame"], latest["face"]
        if frame is None:
            time.sleep(0.05)
            continue
        ok, jpg = cv2.imencode(".jpg", draw(frame, face))
        if ok:
            yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg.tobytes() + b"\r\n"
        time.sleep(0.07)   # about 14 frames per second is enough


@app.route("/cam")
def cam():
    """A tiny page with only the live camera, for the phone app's WebViewer."""
    return '<body style="margin:0;background:#000"><img src="/video" style="width:100%"></body>'


@app.route("/video")
def video():
    return Response(mjpeg_stream(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/people")
def people():
    return jsonify([p["name"] for p in load_db()])


@app.route("/enroll", methods=["POST"])
def enroll():
    data = form()
    name = data.get("name", "").strip()
    phone = data.get("phone", "").strip()
    if not name or not phone:
        return jsonify(ok=False, message="Type a name and a phone number.")

    feature = current_face_feature()
    if feature is None:
        return jsonify(ok=False, message="No face found. Look at the camera and try again.")

    db = load_db()
    person = find_person(db, name)
    if person is None:
        person = {"name": name, "phone": phone, "features": []}
        db.append(person)
    person["phone"] = phone
    person["features"].append(feature.flatten().tolist())

    # The phone app also sends where you are now. We save it as "home".
    home = get_location(data)
    if home:
        person["home"] = home
    save_db(db)
    where = " Home location saved." if home else " (No GPS, so no home location.)"
    return jsonify(ok=True, message=f"Enrolled {name} (photo {len(person['features'])})." + where)


@app.route("/login/face", methods=["POST"])
def login_face():
    data = form()
    name = data.get("name", "")
    person = find_person(load_db(), name)
    if person is None:
        return jsonify(ok=False, message="That name is not enrolled.")

    feature = current_face_feature()
    if feature is None:
        return jsonify(ok=False, message="No face found. Look at the camera and try again.")

    # Compare with every enrolled photo of this person and keep the best score
    scores = [similarity(feature, np.array(f, dtype=np.float32).reshape(1, -1)) for f in person["features"]]
    score = max(scores)

    if score < MATCH_THRESHOLD:
        return jsonify(ok=False, score=round(score, 3),
                       message=f"Face does not match {name} (score {score:.3f}, need {MATCH_THRESHOLD}).")

    # Factor 1 passed. Now check the RISK using location (progressive authentication).
    # Near home = low risk -> face is enough. Far away or unknown = high risk -> also need a code.
    here = get_location(data)
    home = person.get("home")
    if here and home:
        dist = distance_m(here, home)
        if dist <= HOME_RADIUS_M:
            return jsonify(ok=True, need_code=False, score=round(score, 3), distance_m=round(dist),
                           message=f"Face matched (score {score:.3f}). You are {dist:.0f} m from home: low risk. Logged in!")
        risk_note = f"You are {dist:.0f} m from home: high risk."
    else:
        risk_note = "Location unknown: high risk."

    # Factor 2: make a random 6-digit code and send it.
    # secrets is safer than random: its numbers can't be predicted.
    code = f"{secrets.randbelow(1_000_000):06d}"
    pending[name.lower()] = {"code": code, "expires": time.time() + CODE_LIFETIME, "tries": 0}
    try:
        send_code(person["phone"], code)
    except Exception as e:
        return jsonify(ok=False, message=f"Face matched, but the code could not be sent: {e}")

    return jsonify(ok=True, need_code=True, score=round(score, 3),
                   message=f"Face matched (score {score:.3f}). {risk_note} Code sent to {mask(person['phone'])}.")


@app.route("/login/code", methods=["POST"])
def login_code():
    data = form()
    name = data.get("name", "").lower()
    code = data.get("code", "").strip()
    p = pending.get(name)

    if p is None:
        return jsonify(ok=False, message="Verify your face first.")
    if time.time() > p["expires"]:
        pending.pop(name)
        return jsonify(ok=False, message="The code expired. Verify your face again.")

    p["tries"] += 1
    if p["tries"] > MAX_TRIES:
        pending.pop(name)
        return jsonify(ok=False, message="Too many wrong codes. Verify your face again.")
    if not secrets.compare_digest(code, p["code"]):
        return jsonify(ok=False, message=f"Wrong code. {MAX_TRIES - p['tries']} tries left.")

    pending.pop(name)
    return jsonify(ok=True, message="Logged in! Both factors passed.")


# =====================================================================
# START EVERYTHING
# =====================================================================
if __name__ == "__main__":
    threading.Thread(target=capture_loop, daemon=True).start()

    # Flask runs in its own thread so the main thread can show the OpenCV window
    threading.Thread(
        target=lambda: app.run(host="0.0.0.0", port=5000, threaded=True, use_reloader=False),
        daemon=True,
    ).start()
    server_url = f"http://{lan_ip()}:5000"
    qr_img = make_qr(server_url)
    cv2.imwrite("qr_connect.png", qr_img)
    print("Website:", server_url, " (QR code saved as qr_connect.png)")
    print("Code sending mode:", SEND_MODE)

    try:
        while True:
            if SHOW_WINDOW:
                with lock:
                    frame, face = latest["frame"], latest["face"]
                if frame is not None:
                    try:
                        cv2.imshow("Face Login (press q to quit)", draw(frame, face))
                        cv2.imshow("Scan to connect", qr_img)
                        if cv2.waitKey(30) & 0xFF == ord("q"):
                            break
                    except cv2.error:
                        print("No screen found, so no OpenCV window. The website still works.")
                        SHOW_WINDOW = False
                else:
                    time.sleep(0.05)
            else:
                time.sleep(1)
    except KeyboardInterrupt:
        pass
    cv2.destroyAllWindows()

from flask import Flask, render_template, Response, jsonify
import cv2
import mediapipe as mp
import numpy as np
from tensorflow.keras.models import load_model

app = Flask(__name__)

# ---------------- CONFIG ----------------
MODEL_PATH = "asl_landmark_model.h5"
LABELS = ["A", "B", "D", "L"]   # MUST match training order
CONFIDENCE_THRESHOLD = 0.5
# ----------------------------------------

# Load trained model
model = load_model(MODEL_PATH)

# MediaPipe setup
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

camera = None
latest_frame = None


@app.route("/")
def index():
    return render_template("index.html")


def gen_frames():
    global camera, latest_frame
    camera = cv2.VideoCapture(0)

    while camera.isOpened():
        success, frame = camera.read()
        if not success:
            break

        latest_frame = frame.copy()

        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )

        ret, buffer = cv2.imencode(".jpg", frame)
        frame = buffer.tobytes()

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + frame + b"\r\n"
        )

    camera.release()


@app.route("/video_feed")
def video_feed():
    return Response(
        gen_frames(),
        mimetype="multipart/x-mixed-replace; boundary=frame"
    )


@app.route("/stop_camera")
def stop_camera():
    global camera
    if camera:
        camera.release()
        camera = None
    return "Camera stopped"


@app.route("/predict", methods=["POST"])
def predict():
    global latest_frame

    if latest_frame is None:
        return jsonify({"prediction": "No Frame", "confidence": 0})

    frame = latest_frame.copy()
    image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(image)

    if not results.multi_hand_landmarks:
        return jsonify({"prediction": "No Hand", "confidence": 0})

    hand_landmarks = results.multi_hand_landmarks[0]

    landmarks = []
    for lm in hand_landmarks.landmark:
        landmarks.extend([lm.x, lm.y, lm.z])

    landmarks = np.array(landmarks).reshape(1, 63)

    # SAME normalization as training
    landmarks = (landmarks - np.min(landmarks)) / (
        np.max(landmarks) - np.min(landmarks) + 1e-6
    )

    prediction = model.predict(landmarks)
    confidence = float(np.max(prediction))
    index = int(np.argmax(prediction))

    print(f"Prediction: {LABELS[index]}, Confidence: {confidence}, All probs: {prediction}")

    if confidence >= CONFIDENCE_THRESHOLD:
        label = LABELS[index]
    else:
        label = "No Sign"

    return jsonify({
        "prediction": label,
        "confidence": round(confidence, 3)
    })


if __name__ == "__main__":
    app.run(debug=True)

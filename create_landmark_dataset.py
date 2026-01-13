import cv2
import os
import numpy as np
import mediapipe as mp
import time

# ---------------- CONFIG ----------------
LABELS = ['A', 'B', 'D', 'L']   # alphabets you want
SAMPLES_PER_LABEL = 30         # number of samples per alphabet
DATA_DIR = 'data'
# ----------------------------------------

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils

hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=1,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.7
)

cap = cv2.VideoCapture(0)

# Create data folders
for label in LABELS:
    path = os.path.join(DATA_DIR, label)
    os.makedirs(path, exist_ok=True)

print("\n📸 DATA COLLECTION STARTED")
print("👉 Press 's' to start capturing for each alphabet")
print("👉 Press 'q' to quit\n")

for label in LABELS:
    print(f"\n✋ Prepare hand sign for alphabet: {label}")
    print("⏳ Press 's' when ready...")

    # Wait until user presses 's'
    while True:
        ret, frame = cap.read()
        cv2.putText(frame, f"Ready for: {label}", (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Sign Language Dataset Collection", frame)

        if cv2.waitKey(1) & 0xFF == ord('s'):
            break

    time.sleep(1)

    # Find the next available count
    existing_files = os.listdir(os.path.join(DATA_DIR, label))
    existing_counts = [int(f.split('.')[0]) for f in existing_files if f.endswith('.npy')]
    if existing_counts:
        count = max(existing_counts) + 1
    else:
        count = 0

    while count < SAMPLES_PER_LABEL:
        ret, frame = cap.read()
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

                landmarks = np.array(landmarks)
                np.save(f"{DATA_DIR}/{label}/{count}.npy", landmarks)
                count += 1

                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )

                cv2.putText(frame,
                            f"{label} : {count}/{SAMPLES_PER_LABEL}",
                            (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1, (255, 0, 0), 2)

                time.sleep(0.05)

        cv2.imshow("Sign Language Dataset Collection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
        ret, frame = cap.read()
        image = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = hands.process(image)

        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                landmarks = []
                for lm in hand_landmarks.landmark:
                    landmarks.extend([lm.x, lm.y, lm.z])

                landmarks = np.array(landmarks)
                np.save(f"{DATA_DIR}/{label}/{count}.npy", landmarks)
                count += 1

                mp_drawing.draw_landmarks(
                    frame, hand_landmarks, mp_hands.HAND_CONNECTIONS
                )

                cv2.putText(frame,
                            f"{label} : {count}/{SAMPLES_PER_LABEL}",
                            (10, 40),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1, (255, 0, 0), 2)

                time.sleep(0.05)

        cv2.imshow("Sign Language Dataset Collection", frame)

        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

print("\n✅ DATA COLLECTION COMPLETED")
cap.release()
cv2.destroyAllWindows()

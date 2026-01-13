import cv2
import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATASET_DIR = os.path.join(BASE_DIR, "asl_images")

os.makedirs(DATASET_DIR, exist_ok=True)

cap = cv2.VideoCapture(0)

print("Press A, B, C ... to capture images")
print("Press Q to quit")

count = {}

while True:
    ret, frame = cap.read()
    if not ret:
        break

    cv2.imshow("Capture ASL Images", frame)

    key = cv2.waitKey(1) & 0xFF

    if key == ord('q'):
        break

    # Capture for A–Z
    if ord('a') <= key <= ord('z'):
        letter = chr(key).upper()

        letter_dir = os.path.join(DATASET_DIR, letter)
        os.makedirs(letter_dir, exist_ok=True)

        count[letter] = count.get(letter, 0) + 1
        img_path = os.path.join(letter_dir, f"{letter}_{count[letter]}.jpg")

        cv2.imwrite(img_path, frame)
        print(f"Saved {img_path}")

cap.release()
cv2.destroyAllWindows()

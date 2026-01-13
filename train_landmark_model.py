import os
import numpy as np
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split

# ---------------- CONFIG ----------------
DATA_DIR = "data"
LABELS = ["A", "B", "D", "L"]   # MUST match dataset folders
MODEL_NAME = "asl_landmark_model.h5"
# ---------------------------------------

X = []
y = []

label_map = {label: idx for idx, label in enumerate(LABELS)}

print("📂 Loading landmark data...")

for label in LABELS:
    folder = os.path.join(DATA_DIR, label)
    count = 0
    for file in os.listdir(folder):
        if file.endswith(".npy"):
            data = np.load(os.path.join(folder, file))
            X.append(data)
            y.append(label_map[label])
            count += 1
    print(f"Loaded {count} samples for {label}")

X = np.array(X)
y = np.array(y)

print("✅ Data loaded")
print("X shape:", X.shape)
print("y shape:", y.shape)

# Normalize per sample (same as in app.py)
for i in range(len(X)):
    X[i] = (X[i] - np.min(X[i])) / (np.max(X[i]) - np.min(X[i]) + 1e-6)

# One-hot encode labels
y = to_categorical(y, num_classes=len(LABELS))

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------- MODEL ----------------
model = Sequential([
    Dense(128, activation="relu", input_shape=(63,)),
    Dropout(0.3),
    Dense(64, activation="relu"),
    Dense(len(LABELS), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

print("🚀 Training started...")
model.fit(
    X_train, y_train,
    epochs=50,
    batch_size=16,
    validation_data=(X_test, y_test)
)

model.save(MODEL_NAME)
print(f"✅ Model saved as {MODEL_NAME}")

import numpy as np
from tensorflow.keras.models import load_model

model = load_model("asl_landmark_model.h5")

# Load one sample from each
for label in ["A", "B", "D", "L"]:
    data = np.load(f"data/{label}/0.npy")
    print(f"Raw {label} shape: {data.shape}, min: {np.min(data)}, max: {np.max(data)}")
    # Normalize
    data = (data - np.min(data)) / (np.max(data) - np.min(data) + 1e-6)
    data = data.reshape(1, 63)
    pred = model.predict(data)
    print(f"{label} prediction: {np.argmax(pred)}, confidence: {np.max(pred)}, probs: {pred}")
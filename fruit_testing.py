import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

# -----------------------------
# CONFIGURATION (FIXED)
# -----------------------------
IMG_SIZE = 64   # 🔴 MUST MATCH TRAINING
CLASS_NAMES = ['Apple', 'Cherry', 'Tomatoe']

TEST_FOLDER = "/Users/aanandsiri/PycharmProjects/PythonProject/fruitclassification/testimage"
MODEL_PATH = "fruit_model.keras"

# -----------------------------
# LOAD MODEL
# -----------------------------
model = load_model(MODEL_PATH)
print("✅ Model loaded successfully")

# -----------------------------
# PREDICTION FUNCTION
# -----------------------------
def predict_image(image_path):
    img = cv2.imread(image_path)
    if img is None:
        print(f"❌ Cannot read image: {image_path}")
        return

    img_resized = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
    img_resized = cv2.GaussianBlur(img_resized, (5, 5), 0)
    img_resized = img_resized / 255.0
    img_resized = np.expand_dims(img_resized, axis=0)

    prediction = model.predict(img_resized)
    class_index = np.argmax(prediction)
    confidence = np.max(prediction)

    label = f"{CLASS_NAMES[class_index]} ({confidence*100:.2f}%)"
    print(f"✅ {os.path.basename(image_path)} → {label}")

    display_img = img.copy()
    cv2.putText(display_img, label, (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow("Fruit Classification Result", display_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

# -----------------------------
# RUN
# -----------------------------
for file in os.listdir(TEST_FOLDER):
    print("📸 Processing:", file)
    if file.lower().endswith((".jpg", ".jpeg", ".png" , "webp")):
        predict_image(os.path.join(TEST_FOLDER, file))


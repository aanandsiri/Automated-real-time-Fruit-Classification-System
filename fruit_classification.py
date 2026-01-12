import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense
from tensorflow.keras.utils import to_categorical

# -----------------------------
# CONFIG
# -----------------------------
DATASET_PATH = "Training"
IMG_SIZE = 64
EPOCHS = 5
BATCH_SIZE = 32

# -----------------------------
# LOAD DATASET
# -----------------------------
X = []
y = []

class_names = sorted(os.listdir(DATASET_PATH))
print("Classes found:", class_names)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png" , "webp")

for label, class_name in enumerate(class_names):
    class_path = os.path.join(DATASET_PATH, class_name)

    for root, _, files in os.walk(class_path):
        for file in files:
            if not file.lower().endswith(IMAGE_EXTENSIONS):
                continue

            img_path = os.path.join(root, file)
            img = cv2.imread(img_path)

            if img is None:
                continue

            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            img = cv2.GaussianBlur(img, (5, 5), 0)

            X.append(img)
            y.append(label)

X = np.array(X, dtype="float32") / 255.0
y = to_categorical(y, num_classes=len(class_names))

print("Total images loaded:", len(X))

# -----------------------------
# TRAIN TEST SPLIT
# -----------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# -----------------------------
# CNN MODEL
# -----------------------------
model = Sequential([
    Conv2D(32, (3, 3), activation="relu", input_shape=(IMG_SIZE, IMG_SIZE, 3)),
    MaxPooling2D(2, 2),

    Conv2D(64, (3, 3), activation="relu"),
    MaxPooling2D(2, 2),

    Flatten(),
    Dense(128, activation="relu"),
    Dense(len(class_names), activation="softmax")
])

model.compile(
    optimizer="adam",
    loss="categorical_crossentropy",
    metrics=["accuracy"]
)

# -----------------------------
# TRAIN MODEL
# -----------------------------
model.fit(
    X_train, y_train,
    validation_data=(X_test, y_test),
    epochs=EPOCHS,
    batch_size=BATCH_SIZE
)

# -----------------------------
# SAVE MODEL
# -----------------------------
model.save("fruit_model.keras")
print("✅ Model saved as fruit_model.keras")

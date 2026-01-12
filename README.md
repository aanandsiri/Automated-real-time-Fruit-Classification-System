
# 🍎 Fruit Classification Using CNN (Python & TensorFlow)

## 📌 Project Overview
This project implements a Fruit Classification system using Convolutional Neural Networks (CNN).
The model classifies fruit images into three categories:

- Apple
- Cherry
- Tomatoe

The project includes:
- A training script to train and save the model
- A testing script to predict fruits from new images

---

## 📂 Project Structure
```
fruitclassification/
│
├── dataset/
│   └── train/
│       ├── Apple/
│       ├── Cherry/
│       └── Tomatoe/
│
├── testimage/
│   ├── apple.jpeg
│   └── cherry.jpeg
│
├── fruit_classification.py
├── fruit_testing.py
├── fruit_model.keras
├── README.md
```

---

## 🧠 Training Dataset
- Located in `dataset/train/`
- Each subfolder name is treated as a class label
- Images should be clear and well-lit
- Supported formats: `.jpg`, `.jpeg`, `.png`

---

## 🏋️ Training Script: fruit_classification.py
- Loads and preprocesses images
- Builds and trains a CNN model
- Saves the trained model as `fruit_model.keras`

---

## 🧪 Testing Dataset
- Located in `testimage/`
- Contains new images for prediction
- One fruit per image is recommended

---

## 🔍 Testing Script: fruit_testing.py
- Loads trained model
- Reads images from `testimage/`
- Predicts fruit class
- Displays prediction results

Example Output:
```
apple.jpeg  → Apple
cherry.jpeg → Cherry
```

---

## 🚀 How to Run

### Install dependencies
```bash
pip install tensorflow opencv-python numpy scikit-learn
```

### Train model
```bash
python fruit_classification.py
```

### Test model
```bash
python fruit_testing.py
```

---





## 👨‍💻 Author
Fruit Classification Project

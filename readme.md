# 🧠 Brain Tumor MRI Classification using EfficientNetB0 (Deep Learning)

This project is a **Brain Tumor Classification System** that uses **Deep Learning (CNN + Transfer Learning)** to classify MRI brain scans into **four categories**:

| Class | Description |
|------|-------------|
| **Glioma** | Tumor originated in glial cells |
| **Meningioma** | Tumor formed in the meninges |
| **Pituitary** | Tumor near the pituitary gland |
| **No Tumor** | Normal MRI without tumor |

The model is trained using **EfficientNetB0** with **fine-tuning** and achieves **~93% accuracy** on the test set.

---

## 🚀 Features

- Uses **EfficientNetB0 (Pretrained on ImageNet)**
- **Two-stage training:** Base training + Fine-tuning
- **Handles class imbalance** using `class_weights`
- Supports **custom image prediction**
- Option to **generate Grad-CAM heatmaps** for model explainability

---

## 📊 Model Performance

| Stage | Accuracy | Loss |
|------|----------|------|
| Initial Training | ~0.90+ val accuracy | Improving steadily |
| Fine-tuning | **0.93+ val accuracy** | Further reduction |
| Final Test Accuracy | **0.92 – 0.94** | Stable & reliable |

---

## 🗂️ Dataset

Dataset Used: **Brain Tumor MRI Dataset (4 Classes)**  
You can download from Kaggle:  
https://www.kaggle.com/datasets/ahmedhamada0/brain-tumor-detection

Folder Structure:

    data/
    ├─ Training/
    │ ├─ glioma/
    │ ├─ meningioma/
    │ ├─ pituitary/
    │ └─ notumor/
    └─ Testing/
       ├─ glioma/
       ├─ meningioma/
       ├─ pituitary/
       └─ notumor/


---

## 🛠️ Tech Stack

| Tool/Library | Purpose |
|------------|---------|
| Python | Main Language |
| TensorFlow / Keras | Deep Learning Framework |
| EfficientNetB0 | Transfer Learning Base Model |
| NumPy / Pandas | Data Handling |
| Matplotlib | Plotting |
| OpenCV | Image Loading |
| Streamlit *(optional)* | Web UI Deployment |

---

## ⚡ Predicting Code

```python
from tensorflow.keras.models import load_model
import cv2
import numpy as np

model = load_model("brain_tumor_classifier.h5")
labels = ["glioma", "meningioma", "pituitary", "notumor"]

def predict(img_path):
    img = cv2.imread(img_path)
    img = cv2.resize(img, (256, 256))
    x = np.expand_dims(img, axis=0)
    x = tf.keras.applications.efficientnet.preprocess_input(x)
    preds = model.predict(x)
    label = labels[np.argmax(preds)]
    confidence = np.max(preds)
    print(f"Prediction: {label} (Confidence: {confidence:.4f})")

predict("sample.jpg")
```

## ⭐ If You Like This Project

Please Star the Repo 🌟
It motivates me to create more ML/DL projects 💙

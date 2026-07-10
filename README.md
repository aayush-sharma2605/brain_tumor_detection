# NeuroScan AI — Brain Tumor Classification

An end-to-end deep learning project that classifies brain MRI scans into four categories using a transfer-learned **EfficientNetB0** model, with a **Flask** web application and **Grad-CAM** explainability heatmaps.

![NeuroScan AI](static/exploration_report.png)

---

## 🧠 Classes Detected

| Class | Description |
|---|---|
| **Glioma** | A tumor originating in the glial cells of the brain or spine |
| **Meningioma** | A tumor arising from the meninges (brain's protective layers) |
| **Pituitary** | A tumor in the pituitary gland at the base of the brain |
| **No Tumor** | Healthy brain MRI with no tumor present |

---

## 📁 Project Structure

```
brain_tumor_detection/
│
├── tumor_dataset/
│   ├── Training/   (glioma, meningioma, notumor, pituitary)
│   └── Testing/    (glioma, meningioma, notumor, pituitary)
│
├── models/                  ← trained model files (.keras)
├── templates/               ← Flask HTML templates
├── static/
│   ├── css/style.css        ← premium UI styles
│   ├── js/app.js            ← frontend interactions
│   └── uploads/             ← user-uploaded MRIs
│
├── app.py                   ← Flask web server
├── train.py                 ← training script
├── predict.py               ← inference helper
├── gradcam.py               ← Grad-CAM heatmaps
├── explore.py               ← dataset exploration
├── generate_dashboard_data.py ← generates dashboard graphs
├── requirements.txt
└── README.md
```

---

## ⚡ Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Explore the Dataset (optional)

```bash
python explore.py
```

Outputs class counts, image size stats, corrupt image checks, and a visual grid saved to `static/exploration_report.png`.

### 3. Train the Model

**EfficientNetB0 (recommended — higher accuracy):**
```bash
python train.py --model efficientnet
```

**Baseline CNN (faster to train, lower accuracy):**
```bash
python train.py --model cnn
```

**Options:**
```
--model         cnn | efficientnet  (default: efficientnet)
--no-finetune   Skip the fine-tuning stage
--epochs N      Override number of epochs
```

Training saves:
- `models/efficientnet_model.keras` or `models/cnn_model.keras`
- `static/EfficientNetB0_history.png` — accuracy/loss curves
- `static/EfficientNetB0_confusion_matrix.png`
- `static/EfficientNetB0_report.txt` — classification report

### 4. Generate Dashboard Data

```bash
python generate_dashboard_data.py
```

Generates all the evaluation charts (ROC, Precision-Recall, feature maps, and Grad-CAM grids) for the model dashboard.

### 5. Run the Flask App

```bash
python app.py
```

Open your browser at **http://localhost:5000**
View the detailed model metrics at **http://localhost:5000/dashboard**

---

## 🌐 Web Application Features

- **Drag-and-drop** MRI upload with live image preview
- **Prediction result** with class name and confidence score
- **Animated probability bars** for all 4 classes
- **Grad-CAM explainability** — Original | Heatmap | Overlay view
- **Comprehensive Performance Dashboard** — ROC curves, Precision-Recall, confusion matrices, and feature maps
- **Error handling** — invalid file types, missing model, corrupt images
- **Premium dark UI** with glassmorphism and smooth animations

---

## 🔬 Model Architecture

### EfficientNetB0 (Transfer Learning)
```
EfficientNetB0 (pretrained on ImageNet, frozen)
→ GlobalAveragePooling2D
→ BatchNormalization
→ Dropout(0.3)
→ Dense(4, softmax)

Fine-tuning: Top 50 EfficientNet layers unfrozen, LR = 1e-5
```

### Baseline CNN
```
Input (224×224×3)
→ Conv2D(32) + BN + MaxPool
→ Conv2D(64) + BN + MaxPool
→ Conv2D(128) + BN + MaxPool
→ Conv2D(256) + BN + MaxPool
→ Flatten → Dense(512) → Dropout(0.5) → Dense(4, softmax)
```

---

## 📊 Training Details

| Setting | Value |
|---|---|
| Image size | 224 × 224 |
| Batch size | 32 |
| Optimizer | Adam |
| Loss | Categorical Crossentropy |
| Head LR (stage 1) | 1e-3 |
| Fine-tune LR (stage 2) | 1e-5 |
| Augmentation | Rotation, zoom, shift (no flip) |
| Early stopping | Yes (patience=7) |
| LR scheduling | ReduceLROnPlateau |

---

## ⚠️ Disclaimer

This project is for **educational purposes only**. It is not a certified medical device and should not be used for clinical diagnosis. Always consult a qualified physician for medical advice.

---

## 🛠️ Tech Stack

- **TensorFlow / Keras** — model training and inference
- **OpenCV** — Grad-CAM heatmap generation
- **Flask** — web application server
- **scikit-learn** — evaluation metrics
- **Matplotlib / Seaborn** — visualization

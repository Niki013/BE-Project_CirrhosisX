# 🧠 Liver Cirrhosis AI Diagnostic System

## 📖 Overview

This project presents an **end-to-end AI-powered diagnostic system** for liver cirrhosis analysis using MRI scans.
It combines **deep learning, machine learning, and explainable AI** to simulate a real-world clinical decision-support pipeline.

The system is designed to:

* Automatically validate MRI scans
* Detect liver cirrhosis
* Predict disease severity
* Provide visual explanations using Grad-CAM

---

## 🔁 System Pipeline

### 1️⃣ Liver Identification

* Ensures the uploaded MRI scan belongs to the liver
* Prevents invalid or irrelevant inputs

### 2️⃣ Cirrhosis Detection

* Classifies MRI into:

  * Healthy
  * Cirrhotic
* Uses **DenseNet121 + XGBoost hybrid model**

### 3️⃣ Disease Staging

* Predicts severity:

  * Early
  * Advance
* Helps in clinical interpretation

### 4️⃣ Explainable AI (Grad-CAM)

* Highlights important regions in MRI scans
* Improves transparency and trust in predictions

---

## 🔍 Detection Model

* **Feature Extractor:** DenseNet121 (Deep CNN)
* **Classifier:** XGBoost
* **Accuracy:** ~88.6%
* Balanced precision and recall across classes

### 📊 Results

![Detection Result](images/detection_result.png)

---

## 🧠 Staging Model

* **Task:** Mild/Moderate vs Severe classification
* **Accuracy:** 86.54%
* **ROC-AUC:** 0.847

### 📊 ROC Curve

![ROC](images/staging_roc.png)

### 📊 Classification Results

![Staging](images/Result2.png.png)
![Staging](images/Staging_acc.png.png)

---

## 💻 Application Interface

The system includes a user-friendly interface built using Gradio, allowing users to:

* Upload MRI scans (.nii / .nii.gz)
* Run AI-based analysis
* View diagnosis and staging
* Visualize Grad-CAM heatmaps

![App UI](images/Result1.png.png)

---

## 🔥 Explainable AI Output

Grad-CAM visualization highlights critical regions contributing to the model’s decision:

![GradCAM](images/Result2.png.png)

---

## 🛠 Tech Stack

* **Programming:** Python
* **Deep Learning:** TensorFlow / Keras, PyTorch
* **Machine Learning:** XGBoost
* **Medical Imaging:** Nibabel, OpenCV
* **Visualization:** Matplotlib, Seaborn
* **Frontend/UI:** Gradio

---

## 🏗 Project Structure

* `backend/` → Core AI pipeline and processing logic
* `frontend/` → Gradio-based user interface
* `models/` → Trained models (excluded due to size)
* `images/` → Output results and visualizations

---

## 📊 Key Insights

* Hybrid model (CNN + XGBoost) improves classification performance
* Detection model achieves strong generalization
* Staging model performance affected by class imbalance
* Explainable AI enhances interpretability in medical domain
* Multi-stage pipeline improves system reliability

---

## ⚠️ Limitations

* Limited dataset for severe cases
* MRI-only analysis (no clinical metadata)
* Model performance may vary on unseen real-world data

---

## 🚀 Future Scope

* Improve staging accuracy with larger balanced datasets
* Deploy as a web-based healthcare application
* Extend to multi-organ disease detection

---

## ⚠️ Disclaimer

* This system is intended for **research and academic purposes only**
* Not a substitute for professional medical diagnosis

---
## 📥 Model Files

Due to GitHub size limitations, trained models are not included.

Download here:
https://drive.google.com/drive/folders/1TxGOMRNgzrzS3SXwjOJlQBvizlbpxdUK?usp=drive_link

## 👩‍💻 Author

**Mansi Nirbhavane**

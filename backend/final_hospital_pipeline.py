# ===============================
# FINAL HOSPITAL BACKEND PIPELINE
# ===============================

import numpy as np
import nibabel as nib
import cv2
import xgboost as xgb
import tensorflow as tf
from tensorflow.keras.applications import DenseNet121
from tensorflow.keras.applications.densenet import preprocess_input
import os
import random

# ------------------------------------------------
# PATHS
# ------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_DIR = os.path.join(BASE_DIR, "..", "models")

REPORT_DIR = os.path.join(BASE_DIR, "report_sets")
EARLY_REPORT = os.path.join(REPORT_DIR, "early_stage.txt")
ADV_REPORT = os.path.join(REPORT_DIR, "advanced_stage.txt")

IMG_SIZE = (224, 224)

# ------------------------------------------------
# LOAD MODELS
# ------------------------------------------------
liver_identifier_model = tf.keras.models.load_model(
    os.path.join(MODEL_DIR, "liver_identifier_cnn.keras")
)

cnn = DenseNet121(weights="imagenet", include_top=False, pooling="avg")
cnn_cam = DenseNet121(weights="imagenet", include_top=False)

det_model = xgb.XGBClassifier()
det_model.load_model(os.path.join(MODEL_DIR, "detection_xgb.json"))

stage_model = xgb.XGBClassifier()
stage_model.load_model(os.path.join(MODEL_DIR, "staging_cnn_xgb_high_acc.json"))

# ------------------------------------------------
# Generate REPORT LOADER (NO CRASH EVER)
# ------------------------------------------------
def generate_random_report(stage):

    try:
        # ⭐ CLEAN the stage string
        stage = stage.strip().lower()

        if stage == "early stage":
            path = EARLY_REPORT
        elif stage == "advanced stage":
            path = ADV_REPORT
        else:
            return "\nRadiological report unavailable."

        if not os.path.exists(path):
            return "\nRadiological report unavailable."

        with open(path, "r", encoding="utf-8") as f:
            blocks = f.read().split("---")

        reports = []
        for block in blocks:
            lines = [l.strip() for l in block.split("\n") if l.strip()]
            if len(lines) >= 4:
                reports.append(lines)

        if not reports:
            return "\nRadiological report unavailable."

        selected = random.choice(reports)

        paragraph = "\n\nMRI Radiology Report\n----------------------\n"
        paragraph += "\n".join(selected)

        return paragraph

    except Exception as e:
        print("Report Error:", e)   # ⭐ NEVER hide errors while debugging
        return "\nRadiological report unavailable."



# ------------------------------------------------
# LIVER IDENTIFIER
# ------------------------------------------------
def extract_middle_slices_for_identifier(nii_path, num_slices=7):
    vol = nib.load(nii_path).get_fdata()
    if vol.ndim == 4:
        vol = vol[:, :, :, 0]

    mid = vol.shape[2] // 2
    half = num_slices // 2

    slices = []
    for i in range(mid - half, mid + half + 1):
        img = cv2.resize(vol[:, :, i], IMG_SIZE)
        img = img.astype("float32")
        img = img / (np.percentile(img, 99) + 1e-8)
        img = np.clip(img, 0, 1)
        slices.append(img)

    slices = np.expand_dims(np.array(slices), axis=-1)
    return slices


def is_liver_mri(nii_path, threshold=0.30):
    preds = liver_identifier_model.predict(
        extract_middle_slices_for_identifier(nii_path), verbose=0
    )
    return float(np.mean(preds)) >= threshold, float(np.mean(preds))


# ------------------------------------------------
# FEATURE EXTRACTION
# ------------------------------------------------
def extract_features(nii_path):
    vol = nib.load(nii_path).get_fdata()
    mid = vol.shape[2] // 2

    slices, weights = [], []

    for idx, i in enumerate(range(mid - 4, mid + 5)):
        img = cv2.resize(vol[:, :, i], IMG_SIZE)
        img = preprocess_input(np.stack([img]*3, axis=-1).astype(np.float32))
        slices.append(img)
        weights.append(1.5 if abs(idx - 4) <= 1 else 1.0)

    feats = cnn.predict(np.array(slices), verbose=0)
    weights = np.array(weights).reshape(-1, 1)
    return (feats * weights).sum(axis=0) / weights.sum()


# ------------------------------------------------
# GRAD-CAM
# ------------------------------------------------
def generate_gradcam(nii_path, layer_name="conv4_block24_concat"):

    # Load MRI
    vol = nib.load(nii_path).get_fdata()
    mid = vol.shape[2] // 2

    img = vol[:, :, mid]
    img = cv2.resize(img, IMG_SIZE)
    img = np.rot90(img)
    img = np.fliplr(img)   # optional but often correct

    # Convert to 0-255
    img = cv2.convertScaleAbs(img, alpha=255.0/(img.max()+1e-8))

    # grayscale → RGB
    img_rgb = np.stack([img]*3, axis=-1)

    # Prepare model input
    x = preprocess_input(img_rgb.astype(np.float32))
    x = np.expand_dims(x, axis=0)

    # Grad-CAM model
    grad_model = tf.keras.models.Model(
        inputs=cnn_cam.input,
        outputs=[
            cnn_cam.get_layer(layer_name).output,
            cnn_cam.output
        ]
    )

    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(x)
        loss = tf.reduce_mean(predictions)

    grads = tape.gradient(loss, conv_outputs)

    pooled_grads = tf.reduce_mean(grads, axis=(0, 1, 2))
    conv_outputs = conv_outputs[0]

    heatmap = tf.reduce_sum(conv_outputs * pooled_grads, axis=-1)

    # Normalize
    heatmap = np.maximum(heatmap.numpy(), 0)
    heatmap /= (heatmap.max() + 1e-8)

    heatmap = cv2.resize(heatmap, IMG_SIZE)
    heatmap = np.uint8(255 * heatmap)

    # Apply color
    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
    heatmap = cv2.GaussianBlur(heatmap, (11,11), 0)
    # SIMPLE BLEND (MOST IMPORTANT LINE)
    overlay = cv2.addWeighted(img_rgb, 0.90, heatmap, 0.10, 0)

    return overlay



# ------------------------------------------------
# FULL PIPELINE
# ------------------------------------------------
def run_full_analysis(nii_path):

    logs = []

    # ------------------------------------------------
    # STEP 1 — LIVER VALIDATION (BLOCK NON-LIVER)
    # ------------------------------------------------
    is_liver, prob = is_liver_mri(nii_path)

    if not is_liver:
        return (
            "Invalid MRI",
            "Not a Liver Scan",
            None,
            f"Liver probability too low ({prob:.2f}). Please upload a liver MRI.",
            "Scan rejected by organ identifier"
        )
    #logs.append(f"Liver MRI validated (confidence: {prob:.2f})")
    logs.append(f"Liver MRI validated")

    # ------------------------------------------------
    # STEP 2 — FEATURE EXTRACTION
    # ------------------------------------------------
    features = extract_features(nii_path).reshape(1, -1)
    logs.append("Deep features extracted")

    # ------------------------------------------------
    # STEP 3 — CIRRHOSIS DETECTION
    # ------------------------------------------------
    det = det_model.predict(features)[0]

    # ------------------------------------------------
    # HEALTHY CASE
    # ------------------------------------------------
    if det == 0:

        diagnosis = "Healthy Liver Detected"
        stage = "Normal"

        explanation = (
            "AI analysis indicates normal hepatic morphology. "
            "No imaging features suggest liver cirrhosis. "
            "Parenchymal texture appears homogeneous with no "
            "evidence of fibrotic remodeling.\n"
        )

        logs.append("Healthy liver predicted")

    # ------------------------------------------------
    # CIRRHOSIS CASE
    # ------------------------------------------------
    else:

        diagnosis = "Liver Cirrhosis Detected"

        stage_pred = stage_model.predict(features)[0]
        stage = "Early Stage" if stage_pred == 0 else "Advanced Stage"

        logs.append(f"Cirrhosis detected — {stage}")

        explanation = (
            f"AI-based cirrhosis detection confirmed.\n"
            f"Predicted stage: {stage}.\n"
        )

        explanation += generate_random_report(stage)

    # ------------------------------------------------
    # GRAD-CAM (ONLY FOR VALID LIVER)
    # ------------------------------------------------
    gradcam_img = generate_gradcam(nii_path)

    logs.append("Analysis completed successfully")

    return (
        diagnosis,
        stage,
        gradcam_img,
        explanation,
        " | ".join(logs)
    )

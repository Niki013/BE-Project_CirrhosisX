# backend/liver_identifier.py

import numpy as np
import nibabel as nib
import cv2
import tensorflow as tf
import os

IMG_SIZE = 224
SLICES = 7

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(
    BASE_DIR, "..", "models", "liver_identifier_cnn.keras"
)

# load model once
liver_model = tf.keras.models.load_model(MODEL_PATH)


def extract_middle_slices(nii_path, num_slices=7):
    vol = nib.load(nii_path).get_fdata()

    if vol.ndim == 4:
        vol = vol[:, :, :, 0]

    mid = vol.shape[2] // 2
    half = num_slices // 2

    slices = []
    for i in range(mid - half, mid + half + 1):
        img = vol[:, :, i]
        img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
        img = img.astype("float32")
        img = img / (np.percentile(img, 99) + 1e-8)
        img = np.clip(img, 0, 1)
        slices.append(img)

    return np.array(slices)


def is_liver_mri(nii_path, threshold=0.5):
    slices = extract_middle_slices(nii_path)

    slices = np.expand_dims(slices, axis=-1)

    preds = liver_model.predict(slices, verbose=0)

    liver_prob = float(np.mean(preds))

    return liver_prob >= threshold, liver_prob

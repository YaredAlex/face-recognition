import cv2
import numpy as np
import insightface
from sklearn.svm import SVC
from sklearn.metrics.pairwise import cosine_similarity

# -----------------------------
# INIT InsightFace
# -----------------------------
app = insightface.app.FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640, 640))

# -----------------------------
# SAMPLE DATA (replace with dataset loop)
# -----------------------------
X, y = [], []

print("[INFO] Loading dataset...")

import os

for file in os.listdir("dataset"):
    if file.endswith(".jpg") or file.endswith(".png"):
        img = cv2.imread(os.path.join("dataset", file))
        name = file.split("_")[0]

        faces = app.get(img)

        for f in faces:
            emb = f.embedding / np.linalg.norm(f.embedding)
            X.append(emb)
            y.append(name)

# -----------------------------
# SVM TRAIN
# -----------------------------
model = SVC(kernel="linear", probability=True)
model.fit(X, y)

print("[INFO] Model ready")

# -----------------------------
# TEST IMAGE
# -----------------------------
img = cv2.imread("dataset/test.jpg")
faces = app.get(img)

for f in faces:
    emb = f.embedding / np.linalg.norm(f.embedding)

    # SVM
    probs = model.predict_proba([emb])[0]
    idx = np.argmax(probs)
    svm_name = model.classes_[idx]

    # Cosine
    sims = cosine_similarity([emb], X)[0]
    cos_name = y[np.argmax(sims)]

    print("SVM:", svm_name)
    print("COS:", cos_name)
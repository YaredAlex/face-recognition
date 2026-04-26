import os
import cv2
import numpy as np
from sklearn.svm import SVC
from sklearn.metrics.pairwise import cosine_similarity
from collections import deque
import insightface

# -----------------------------
# CONFIG
# -----------------------------
DATASET_PATH = "dataset"
CROPPED_PATH = "cropped_faces"

os.makedirs(CROPPED_PATH, exist_ok=True)

# -----------------------------
# INIT INSIGHTFACE (ArcFace embeddings)
# -----------------------------
app = insightface.app.FaceAnalysis(name="buffalo_l")
app.prepare(ctx_id=0, det_size=(640, 640))

# -----------------------------
# STORAGE
# -----------------------------
X = []
y = []

# -----------------------------
# LOAD DATASET
# -----------------------------
print("[INFO] Processing dataset...")

for file in os.listdir(DATASET_PATH):
    if not file.lower().endswith((".jpg", ".png")):
        continue

    path = os.path.join(DATASET_PATH, file)
    img = cv2.imread(path)

    if img is None:
        continue

    name = file.split("_")[0]

    faces = app.get(img)

    if len(faces) == 0:
        print(f"[NO FACE] {file}")
        continue

    for i, face in enumerate(faces):
        emb = face.embedding  # 512-D ArcFace vector
        emb = emb / np.linalg.norm(emb)

        X.append(emb)
        y.append(name)

        # save crop for inspection
        x1, y1, x2, y2 = face.bbox.astype(int)
        crop = img[y1:y2, x1:x2]
        if crop.size > 0:
            cv2.imwrite(os.path.join(CROPPED_PATH, f"{name}_{i}.jpg"), crop)

print(f"[INFO] Samples: {len(X)}")

# -----------------------------
# TRAIN SVM MODEL
# -----------------------------
print("[INFO] Training SVM...")

svm_model = SVC(kernel="linear", probability=True)
svm_model.fit(X, y)

print("[INFO] SVM ready")

# -----------------------------
# COSINE DATABASE (mean embeddings per class)
# -----------------------------
class_embeddings = {}

for emb, label in zip(X, y):
    if label not in class_embeddings:
        class_embeddings[label] = []
    class_embeddings[label].append(emb)

cosine_db = []
cosine_labels = []

for name, embs in class_embeddings.items():
    avg = np.mean(embs, axis=0)
    avg = avg / np.linalg.norm(avg)
    cosine_db.append(avg)
    cosine_labels.append(name)

cosine_db = np.array(cosine_db)

# -----------------------------
# RECOGNITION FUNCTIONS
# -----------------------------
def svm_predict(emb):
    probs = svm_model.predict_proba([emb])[0]
    idx = np.argmax(probs)
    return svm_model.classes_[idx], probs[idx] * 100


def cosine_predict(emb):
    sims = cosine_similarity([emb], cosine_db)[0]
    idx = np.argmax(sims)
    return cosine_labels[idx], sims[idx] * 100

# -----------------------------
# TEMPORAL SMOOTHING
# -----------------------------
history_svm = deque(maxlen=5)
history_cos = deque(maxlen=5)

# -----------------------------
# WEBCAM
# -----------------------------
cap = cv2.VideoCapture(0)

print("[INFO] Running... Press ESC to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    faces = app.get(frame)

    for face in faces:
        emb = face.embedding
        emb = emb / np.linalg.norm(emb)

        # ---------------- SVM ----------------
        svm_name, svm_conf = svm_predict(emb)
        history_svm.append(svm_name)
        svm_final = max(set(history_svm), key=history_svm.count)

        # ---------------- COSINE ----------------
        cos_name, cos_conf = cosine_predict(emb)
        history_cos.append(cos_name)
        cos_final = max(set(history_cos), key=history_cos.count)

        # ---------------- DRAW ----------------
        x1, y1, x2, y2 = face.bbox.astype(int)

        cv2.rectangle(frame, (x1, y1), (x2, y2), (255, 255, 255), 2)

        text1 = f"SVM: {svm_final} ({svm_conf:.1f}%)"
        text2 = f"COS: {cos_final} ({cos_conf:.1f}%)"

        cv2.putText(frame, text1, (x1, y1 - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

        cv2.putText(frame, text2, (x1, y1 - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)

    cv2.imshow("SVM vs Cosine Comparison", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
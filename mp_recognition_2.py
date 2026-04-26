import os
import cv2
import numpy as np
import mediapipe as mp
from sklearn.svm import SVC
from sklearn.metrics.pairwise import cosine_similarity
from collections import deque

# -----------------------------
# CONFIG
# -----------------------------
DATASET_PATH = "dataset"
CROPPED_PATH = "cropped_faces"

DETECTOR_MODEL = "models/blaze_face_full_range.tflite"
EMBEDDER_MODEL = "models/mobilenet_v3_small_075_224_embedder.tflite"
LANDMARK_MODEL = "models/face_landmarker.task"

INPUT_SIZE = 224

os.makedirs(CROPPED_PATH, exist_ok=True)

# -----------------------------
# INIT MEDIAPIPE
# -----------------------------
BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode

FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions

ImageEmbedder = mp.tasks.vision.ImageEmbedder
ImageEmbedderOptions = mp.tasks.vision.ImageEmbedderOptions

FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions

face_detector = FaceDetector.create_from_options(
    FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=DETECTOR_MODEL),
        running_mode=VisionRunningMode.IMAGE
    )
)

embedder = ImageEmbedder.create_from_options(
    ImageEmbedderOptions(
        base_options=BaseOptions(model_asset_path=EMBEDDER_MODEL),
        l2_normalize=True
    )
)

landmarker = FaceLandmarker.create_from_options(
    FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=LANDMARK_MODEL),
        running_mode=VisionRunningMode.IMAGE
    )
)

# -----------------------------
# FUNCTIONS
# -----------------------------
def detect_faces(image):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
    return face_detector.detect(mp_image).detections


def extract_face(image, detection):
    bbox = detection.bounding_box
    x, y, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height

    cx, cy = x + w // 2, y + h // 2
    size = int(max(w, h) * 1.4)

    x1 = max(0, cx - size // 2)
    y1 = max(0, cy - size // 2)
    x2 = min(image.shape[1], cx + size // 2)
    y2 = min(image.shape[0], cy + size // 2)

    return image[y1:y2, x1:x2]


def align_face(face_img):
    rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = landmarker.detect(mp_image)

    if not result.face_landmarks:
        return face_img

    lm = result.face_landmarks[0]

    left_eye = lm[33]
    right_eye = lm[263]

    h, w, _ = face_img.shape

    lx, ly = int(left_eye.x * w), int(left_eye.y * h)
    rx, ry = int(right_eye.x * w), int(right_eye.y * h)

    angle = np.degrees(np.arctan2(ry - ly, rx - lx))

    M = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(face_img, M, (w, h))


def get_embedding(face_img):
    face_img = align_face(face_img)
    face_img = cv2.resize(face_img, (INPUT_SIZE, INPUT_SIZE))

    rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    emb = embedder.embed(mp_image).embeddings[0].embedding
    emb = emb / np.linalg.norm(emb)

    return emb

# -----------------------------
# DATASET STORAGE
# -----------------------------
X = []
y = []

cosine_db = {}

# -----------------------------
# LOAD DATASET
# -----------------------------
print("[INFO] Loading dataset...")

for file in os.listdir(DATASET_PATH):
    if not file.lower().endswith((".jpg", ".png")):
        continue

    path = os.path.join(DATASET_PATH, file)
    img = cv2.imread(path)

    if img is None:
        continue

    name = file.split("_")[0]

    detections = detect_faces(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    if not detections:
        continue

    for i, det in enumerate(detections):
        face = extract_face(img, det)

        if face.size == 0:
            continue

        emb = get_embedding(face)

        # SVM dataset
        X.append(emb)
        y.append(name)

        # cosine dataset
        if name not in cosine_db:
            cosine_db[name] = []
        cosine_db[name].append(emb)

        # save crop
        cv2.imwrite(os.path.join(CROPPED_PATH, f"{name}_{i}.jpg"), face)

print(f"[INFO] Samples: {len(X)}")

# -----------------------------
# TRAIN SVM
# -----------------------------
print("[INFO] Training SVM...")
svm_model = SVC(kernel="linear", probability=True)
svm_model.fit(X, y)

# -----------------------------
# BUILD COSINE CENTROIDS
# -----------------------------
cosine_vectors = []
cosine_labels = []

for name, embs in cosine_db.items():
    avg = np.mean(embs, axis=0)
    avg = avg / np.linalg.norm(avg)

    cosine_vectors.append(avg)
    cosine_labels.append(name)

cosine_vectors = np.array(cosine_vectors)

# -----------------------------
# COSINE FUNCTION
# -----------------------------
def cosine_predict(emb):
    sims = cosine_similarity([emb], cosine_vectors)[0]
    idx = np.argmax(sims)

    return cosine_labels[idx], sims[idx] * 100

# -----------------------------
# TEMPORAL SMOOTHING
# -----------------------------
history = deque(maxlen=5)

# -----------------------------
# REAL-TIME
# -----------------------------
cap = cv2.VideoCapture(0)

print("[INFO] Running... Press ESC to exit")

while True:
    ret, frame = cap.read()
    if not ret:
        break

    detections = detect_faces(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    for det in detections:
        face = extract_face(frame, det)

        if face.size == 0:
            continue

        emb = get_embedding(face)

        # ---------------- SVM ----------------
        probs = svm_model.predict_proba([emb])[0]
        idx = np.argmax(probs)

        svm_name = svm_model.classes_[idx]
        svm_conf = probs[idx] * 100

        # ---------------- COSINE ----------------
        cos_name, cos_conf = cosine_predict(emb)

        # ---------------- FINAL DECISION ----------------
        final_name = svm_name if svm_conf > 50 else "Unknown"

        history.append(final_name)
        final_name = max(set(history), key=history.count)

        # ---------------- DRAW ----------------
        bbox = det.bounding_box
        x, y, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height

        color = (0, 255, 0) if final_name != "Unknown" else (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        cv2.putText(frame,
                    f"SVM: {svm_name} ({svm_conf:.1f}%)",
                    (x, y - 25),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 255, 0),
                    2)

        cv2.putText(frame,
                    f"COS: {cos_name} ({cos_conf:.1f}%)",
                    (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.6,
                    (0, 0, 255),
                    2)

    cv2.imshow("SVM vs Cosine Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
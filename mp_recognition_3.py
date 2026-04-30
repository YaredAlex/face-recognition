import os
import cv2
import numpy as np
import mediapipe as mp
from sklearn.metrics.pairwise import cosine_similarity
from collections import deque
from insightface.app import FaceAnalysis

# -----------------------------
# CONFIG
# -----------------------------
DATASET_PATH = "dataset"
CROPPED_PATH = "cropped_faces"

DETECTOR_MODEL = "models/blaze_face_full_range.tflite"
LANDMARK_MODEL = "models/face_landmarker.task"

os.makedirs(CROPPED_PATH, exist_ok=True)

# -----------------------------
# INIT MEDIAPIPE
# -----------------------------
BaseOptions = mp.tasks.BaseOptions
VisionRunningMode = mp.tasks.vision.RunningMode

FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions

FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions

face_detector = FaceDetector.create_from_options(
    FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=DETECTOR_MODEL),
        running_mode=VisionRunningMode.IMAGE
    )
)

landmarker = FaceLandmarker.create_from_options(
    FaceLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=LANDMARK_MODEL),
        running_mode=VisionRunningMode.IMAGE,
        num_faces=1
    )
)

# -----------------------------
# INIT INSIGHTFACE
# -----------------------------
app = FaceAnalysis(name="buffalo_l")  # strong ArcFace model
app.prepare(ctx_id=0, det_size=(640, 640))

# -----------------------------
# FUNCTIONS
# -----------------------------
def detect_faces(image):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
    result = face_detector.detect(mp_image)
    return result.detections if result.detections else []


def extract_face(image, detection):
    bbox = detection.bounding_box
    x, y, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height

    x, y = max(0, x), max(0, y)
    return image[y:y + h, x:x + w]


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


# -----------------------------
# INSIGHTFACE EMBEDDING
# -----------------------------
def get_insightface_embedding(face_img):
    aligned = align_face(face_img)

    # InsightFace expects BGR image
    faces = app.get(aligned)

    if len(faces) == 0:
        return None

    emb = faces[0].embedding

    # Normalize
    emb = emb / np.linalg.norm(emb)

    return emb


# -----------------------------
# LOAD DATASET
# -----------------------------
print("[INFO] Loading dataset...")

cosine_db = {}

for file in os.listdir(DATASET_PATH):
    if not file.lower().endswith((".jpg", ".png")):
        continue

    path = os.path.join(DATASET_PATH, file)
    img = cv2.imread(path)

    if img is None:
        continue

    name = file.split("_")[0]

    detections = detect_faces(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))

    for i, det in enumerate(detections):
        face = extract_face(img, det)

        if face.size == 0:
            continue

        emb = get_insightface_embedding(face)

        if emb is None:
            continue

        if name not in cosine_db:
            cosine_db[name] = []

        cosine_db[name].append(emb)

        cv2.imwrite(os.path.join(CROPPED_PATH, f"{name}_{i}.jpg"), face)

print(f"[INFO] People loaded: {len(cosine_db)}")

# -----------------------------
# BUILD CENTROIDS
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
# PREDICTION
# -----------------------------
def cosine_predict(emb, threshold=0.6):
    sims = cosine_similarity([emb], cosine_vectors)[0]
    idx = np.argmax(sims)

    if sims[idx] < threshold:
        return "Unknown", sims[idx] * 100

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

        emb = get_insightface_embedding(face)

        if emb is None:
            continue

        name, conf = cosine_predict(emb)

        history.append(name)
        final_name = max(set(history), key=history.count)

        bbox = det.bounding_box
        x, y, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height

        color = (0, 255, 0) if final_name != "Unknown" else (0, 0, 255)

        cv2.rectangle(frame, (x, y), (x + w, y + h), color, 2)

        cv2.putText(frame,
                    f"{final_name} ({conf:.1f}%)",
                    (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.7,
                    color,
                    2)

    cv2.imshow("InsightFace Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
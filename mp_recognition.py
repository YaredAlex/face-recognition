import os
import cv2
import numpy as np
import mediapipe as mp
from sklearn.svm import SVC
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
THRESHOLD = 0.6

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

# Detector
face_detector = FaceDetector.create_from_options(
    FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=DETECTOR_MODEL),
        running_mode=VisionRunningMode.IMAGE
    )
)

# Embedder
embedder = ImageEmbedder.create_from_options(
    ImageEmbedderOptions(
        base_options=BaseOptions(model_asset_path=EMBEDDER_MODEL),
        l2_normalize=True
    )
)

# Landmarker (for alignment)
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
    result = face_detector.detect(mp_image)
    return result.detections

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

# -----------------------------
# FACE ALIGNMENT (KEY UPGRADE)
# -----------------------------
def align_face(face_img):
    rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = landmarker.detect(mp_image)

    if not result.face_landmarks:
        return face_img

    landmarks = result.face_landmarks[0]

    # Left eye (approx index 33), Right eye (263)
    left_eye = landmarks[33]
    right_eye = landmarks[263]

    h, w, _ = face_img.shape

    lx, ly = int(left_eye.x * w), int(left_eye.y * h)
    rx, ry = int(right_eye.x * w), int(right_eye.y * h)

    angle = np.degrees(np.arctan2(ry - ly, rx - lx))

    center = (w // 2, h // 2)
    M = cv2.getRotationMatrix2D(center, angle, 1.0)

    aligned = cv2.warpAffine(face_img, M, (w, h))
    return aligned

# -----------------------------
# EMBEDDING
# -----------------------------
def get_embedding(face_img):
    face_img = align_face(face_img)
    face_img = cv2.resize(face_img, (INPUT_SIZE, INPUT_SIZE))

    rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = embedder.embed(mp_image)
    emb = result.embeddings[0].embedding

    return emb / np.linalg.norm(emb)

# -----------------------------
# LOAD DATASET
# -----------------------------
X = []
y = []

print("[INFO] Loading dataset...")

for file in os.listdir(DATASET_PATH):
    if not file.lower().endswith((".jpg", ".png")):
        continue

    path = os.path.join(DATASET_PATH, file)
    image = cv2.imread(path)

    if image is None:
        continue

    name = file.split("_")[0]

    detections = detect_faces(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    if not detections:
        continue

    for i, det in enumerate(detections):
        face = extract_face(image, det)

        if face.size == 0:
            continue

        emb = get_embedding(face)

        X.append(emb)
        y.append(name)

        cv2.imwrite(os.path.join(CROPPED_PATH, f"{name}_{i}.jpg"), face)

print(f"[INFO] Samples: {len(X)}")

# -----------------------------
# TRAIN SVM (KEY UPGRADE)
# -----------------------------
print("[INFO] Training SVM...")

model = SVC(kernel="linear", probability=True)
model.fit(X, y)

# -----------------------------
# TEMPORAL SMOOTHING
# -----------------------------
history = deque(maxlen=5)

# -----------------------------
# REAL-TIME
# -----------------------------
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    detections = detect_faces(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))

    if detections:
        for det in detections:
            face = extract_face(frame, det)

            if face.size == 0:
                continue

            emb = get_embedding(face)

            probs = model.predict_proba([emb])[0]
            idx = np.argmax(probs)

            name = model.classes_[idx]
            confidence = probs[idx] * 100

            if confidence < 60:
                name = "Unknown"

            history.append(name)
            final_name = max(set(history), key=history.count)

            bbox = det.bounding_box
            x, y, w, h = bbox.origin_x, bbox.origin_y, bbox.width, bbox.height

            color = (0,255,0) if final_name != "Unknown" else (0,0,255)

            cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
            cv2.putText(frame, f"{final_name} ({confidence:.2f}%)",
                        (x, y-10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

    cv2.imshow("Face Recognition (Aligned + SVM)", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
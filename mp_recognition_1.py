import os
import cv2
import numpy as np
import mediapipe as mp
from sklearn.metrics.pairwise import cosine_similarity
from collections import deque

# -----------------------------
# CONFIG
# -----------------------------
DATASET_PATH = "dataset"
CROPPED_PATH = "cropped_faces"
DETECTOR_MODEL = "models/blaze_face_full_range.tflite"
EMBEDDER_MODEL = "models/mobilenet_v3_small_075_224_embedder.tflite"

THRESHOLD = 0.6
TOP_K = 3
INPUT_SIZE = 224  # required by your embedder

os.makedirs(CROPPED_PATH, exist_ok=True)

# -----------------------------
# INIT MEDIAPIPE TASKS API
# -----------------------------
BaseOptions = mp.tasks.BaseOptions

FaceDetector = mp.tasks.vision.FaceDetector
FaceDetectorOptions = mp.tasks.vision.FaceDetectorOptions

ImageEmbedder = mp.tasks.vision.ImageEmbedder
ImageEmbedderOptions = mp.tasks.vision.ImageEmbedderOptions

VisionRunningMode = mp.tasks.vision.RunningMode

face_detector = FaceDetector.create_from_options(
    FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=DETECTOR_MODEL),
        running_mode=VisionRunningMode.IMAGE
    )
)

embedder = ImageEmbedder.create_from_options(
    ImageEmbedderOptions(
        base_options=BaseOptions(model_asset_path=EMBEDDER_MODEL),
        l2_normalize=True,
        # quantize=True
    # running_mode=VisionRunningMode.IMAGE
    )
)

# -----------------------------
# STORAGE (grouped by person)
# -----------------------------
person_embeddings = {}

# -----------------------------
# DETECT FACES
# -----------------------------
def detect_faces(image):
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=image)
    result = face_detector.detect(mp_image)
    return result.detections

# -----------------------------
# BETTER FACE CROP (square)
# -----------------------------
def extract_face(image, detection):
    bbox = detection.bounding_box

    x, y = bbox.origin_x, bbox.origin_y
    w, h = bbox.width, bbox.height

    cx, cy = x + w // 2, y + h // 2
    size = int(max(w, h) * 1.4)

    x1 = max(0, cx - size // 2)
    y1 = max(0, cy - size // 2)
    x2 = min(image.shape[1], cx + size // 2)
    y2 = min(image.shape[0], cy + size // 2)

    return image[y1:y2, x1:x2]

# -----------------------------
# GET EMBEDDING (normalized)
# -----------------------------
def get_embedding(face_img):
    face_img = cv2.resize(face_img, (INPUT_SIZE, INPUT_SIZE))

    rgb = cv2.cvtColor(face_img, cv2.COLOR_BGR2RGB)
    mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

    result = embedder.embed(mp_image)
    emb = result.embeddings[0].embedding

    # extra normalization (important after averaging)
    return emb / np.linalg.norm(emb)

# -----------------------------
# LOAD DATASET
# -----------------------------
print("[INFO] Processing dataset...")

for file in os.listdir(DATASET_PATH):
    if not (file.endswith(".jpg") or file.endswith(".png")):
        continue

    path = os.path.join(DATASET_PATH, file)
    image = cv2.imread(path)

    if image is None:
        continue

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    detections = detect_faces(rgb)

    if not detections:
        print(f"[NO FACE] {file}")
        continue

    name = file.split("_")[0]

    if name not in person_embeddings:
        person_embeddings[name] = []

    for i, det in enumerate(detections):
        face_crop = extract_face(image, det)

        if face_crop.size == 0:
            continue

        try:
            emb = get_embedding(face_crop)
            person_embeddings[name].append(emb)

            # Save cropped face for inspection
            save_path = os.path.join(CROPPED_PATH, f"{name}_{i}.jpg")
            cv2.imwrite(save_path, face_crop)

            print(f"[OK] {file} -> face saved")

        except Exception as e:
            print(f"[ERROR] {file}: {e}")

# -----------------------------
# AVERAGE EMBEDDINGS
# -----------------------------
known_embeddings = []
known_names = []

for name, embs in person_embeddings.items():
    avg_emb = np.mean(embs, axis=0)
    avg_emb = avg_emb / np.linalg.norm(avg_emb)

    known_embeddings.append(avg_emb)
    known_names.append(name)

print(f"[INFO] Total identities: {len(known_names)}")

# -----------------------------
# RECOGNITION (Top-K)
# -----------------------------
def recognize_face(embedding):
    if len(known_embeddings) == 0:
        return "Unknown", 0
    # Compute cosine similarity.
    similarity = ImageEmbedder.cosine_similarity(
    embedding,
    known_embeddings[0])
    print("similarity is ",similarity)
    similarities = cosine_similarity([embedding], known_embeddings)[0]
    # Compute cosine similarity.
    top_k_idx = np.argsort(similarities)[-TOP_K:]
    top_scores = similarities[top_k_idx]

    avg_score = np.mean(top_scores)
    best_idx = top_k_idx[np.argmax(top_scores)]

    percent = avg_score * 100

    if avg_score > THRESHOLD:
        return known_names[best_idx], percent

    return "Unknown", percent

# -----------------------------
# TEMPORAL SMOOTHING
# -----------------------------
history = deque(maxlen=5)

# -----------------------------
# REAL-TIME WEBCAM
# -----------------------------
cap = cv2.VideoCapture(0)

print("[INFO] Starting webcam... Press ESC to exit")

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    detections = detect_faces(rgb)

    if detections:
        for det in detections:
            face_crop = extract_face(frame, det)

            if face_crop.size == 0:
                continue

            try:
                emb = get_embedding(face_crop)
                name, percent = recognize_face(emb)

                history.append(name)
                final_name = max(set(history), key=history.count)

                bbox = det.bounding_box
                x, y = bbox.origin_x, bbox.origin_y
                w, h = bbox.width, bbox.height

                color = (0,255,0) if final_name != "Unknown" else (0,0,255)
                label = f"{final_name} ({percent:.2f}%)"

                cv2.rectangle(frame, (x,y), (x+w,y+h), color, 2)
                cv2.putText(frame, label, (x, y-10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

            except Exception as e:
                print("Runtime error:", e)

    cv2.imshow("Improved Face Recognition", frame)

    if cv2.waitKey(1) & 0xFF == 27:
        break

cap.release()
cv2.destroyAllWindows()
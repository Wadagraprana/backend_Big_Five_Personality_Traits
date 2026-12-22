"""
Big Five Preprocessing
======================
Video -> 5 wajah terbaik (224x224) + emotion 7-d (+ ArcFace 512-d)

Port dari notebook Part 1 (cells c012, c014, c018, c020) dan to_tensor (c030).
Input harus SAMA dengan saat training, kalau tidak prediksi akan bergeser:
- 5 segmen, stride 5, skor = sharpness 0.8 + alignment 0.2, MTCNN hanya di top-3 frame tertajam
- crop 224x224 (INTER_AREA), lalu JPEG q=95 encode/decode (Part 1 menyimpan crop sebagai JPEG)
- emotion DeepFace (detector_backend="skip"), ArcFace hanya untuk stage dengan config["arcface"]
- RGB, /255, normalisasi ImageNet, TANPA flip (flip hanya saat training)
"""

from typing import Any, Callable, Dict, List, Optional

import cv2
import numpy as np

EMOTION_ORDER = ["angry", "disgust", "fear", "happy", "sad", "surprise", "neutral"]
NEUTRAL = np.array([0, 0, 0, 0, 0, 0, 1], dtype=np.float32)

DEFAULT_SETTINGS = dict(num_segments=5, frame_stride=5, sharpness_weight=0.8, alignment_weight=0.2,
                        align_topk=3, img_size=224, jpeg_quality=95)


# ===========================================
# Face detector (c012)
# ===========================================

class HaarFallback:
    """Dipakai hanya jika facenet-pytorch gagal di-load; tanpa landmark -> alignment dari posisi pusat wajah"""

    def __init__(self):
        if not hasattr(cv2, "CascadeClassifier"):
            raise RuntimeError("Tidak ada face detector: install facenet-pytorch (MTCNN) atau opencv-python-headless<5 (Haar)")
        self.cascade = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")

    def detect(self, rgb, landmarks=True):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        faces = self.cascade.detectMultiScale(gray, 1.1, 5, minSize=(30, 30))
        if len(faces) == 0:
            return None, None, None
        boxes = np.array([[x, y, x + w, y + h] for x, y, w, h in faces], dtype=np.float64)
        areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
        return boxes, areas / areas.max(), None


def create_detector(kind: Optional[str] = "mtcnn", device: str = "cpu"):
    """
    Buat face detector yang sama dengan training (bundle["preprocess"]["face_detector"])

    Returns:
        (detector, nama detector yang benar-benar dipakai)
    """
    if kind != "haar":
        try:
            from facenet_pytorch import MTCNN
            return MTCNN(keep_all=True, device=device, post_process=False), "mtcnn"
        except Exception as error:
            print("WARNING: MTCNN tidak tersedia (", type(error).__name__, error, ") -> pakai Haar cascade.")
    return HaarFallback(), "haar"


# ===========================================
# Frame selection (c014)
# ===========================================

def laplacian_var(frame_bgr):
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def alignment_from_landmarks(pts):
    # pts: (5,2) = left eye, right eye, nose, mouth-left, mouth-right
    left_eye, right_eye, nose, mouth_l, mouth_r = [np.asarray(p, dtype=np.float64) for p in pts]
    eye_dist = np.linalg.norm(right_eye - left_eye) + 1e-6
    eye_mid_x = (left_eye[0] + right_eye[0]) / 2
    yaw = abs(nose[0] - eye_mid_x) / eye_dist
    roll = abs(right_eye[1] - left_eye[1]) / eye_dist
    mouth_yaw = abs((mouth_l[0] + mouth_r[0]) / 2 - eye_mid_x) / eye_dist
    return float(np.exp(-(yaw + roll + mouth_yaw)))


def detect_face(detector, frame_bgr):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    boxes, probs, points = detector.detect(rgb, landmarks=True)
    if boxes is None or len(boxes) == 0:
        return None
    i = int(np.argmax(probs))
    pts = None if points is None else np.asarray(points[i], dtype=np.float64)
    return np.asarray(boxes[i], dtype=np.float64), pts


def center_alignment(bbox, frame_shape):
    # fallback tanpa landmark: seberapa dekat pusat wajah ke pusat frame (1 = tepat di tengah)
    h, w = frame_shape[:2]
    cx, cy = (bbox[0] + bbox[2]) / 2, (bbox[1] + bbox[3]) / 2
    return float(np.exp(-2.0 * np.hypot((cx - w / 2) / w, (cy - h / 2) / h)))


def count_frames(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if n <= 0:
        n = 0
        while cap.grab():
            n += 1
    cap.release()
    return n


def crop_face(frame_bgr, bbox, img_size=224):
    if bbox is None:
        crop = frame_bgr
    else:
        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [int(round(v)) for v in bbox]
        x1, y1, x2, y2 = max(0, x1), max(0, y1), min(w, x2), min(h, y2)
        crop = frame_bgr[y1:y2, x1:x2] if (x2 - x1) > 4 and (y2 - y1) > 4 else frame_bgr
    return cv2.resize(crop, (img_size, img_size), interpolation=cv2.INTER_AREA)


def jpeg_roundtrip(img_bgr, quality=95):
    # Part 1 menyimpan crop sebagai JPEG lalu membacanya lagi -> lakukan hal yang sama
    ok, buf = cv2.imencode(".jpg", img_bgr, [cv2.IMWRITE_JPEG_QUALITY, int(quality)])
    return cv2.imdecode(buf, cv2.IMREAD_COLOR) if ok else img_bgr


def select_best_frames(video_path, detector, settings: Dict[str, Any]) -> Optional[List[Dict[str, Any]]]:
    """
    Pilih 1 frame terbaik per segmen (Pseudocode 3.3 / 3.4)

    Returns:
        List 5 record dict(face BGR uint8 [224,224,3], frame_idx, face_found, duplicated, ...) atau None
    """
    n_seg, stride, topk = settings["num_segments"], settings["frame_stride"], settings["align_topk"]
    w_sharp, w_align = settings["sharpness_weight"], settings["alignment_weight"]
    img_size, jpeg_q = settings["img_size"], settings["jpeg_quality"]

    n_frames = count_frames(video_path)
    if n_frames <= 0:
        return None
    cap = cv2.VideoCapture(str(video_path))
    seg_top = [[] for _ in range(n_seg)]      # (sharp, idx, frame) tertajam per segmen
    seg_first = [None] * n_seg                # (sharp, idx, frame) frame pertama segmen
    all_sharp, idx = [], 0
    while cap.grab():
        if idx % stride == 0:
            ok, frame = cap.retrieve()
            if ok:
                seg = min(n_seg - 1, idx * n_seg // n_frames)
                s = laplacian_var(frame)
                all_sharp.append(s)
                entry = (s, idx, frame)
                if seg_first[seg] is None:
                    seg_first[seg] = entry
                seg_top[seg].append(entry)
                seg_top[seg].sort(key=lambda e: e[0], reverse=True)
                del seg_top[seg][topk:]
        idx += 1
    cap.release()
    if not all_sharp:
        return None

    lo, hi = min(all_sharp), max(all_sharp)
    norm = lambda s: 1.0 if hi - lo < 1e-9 else (s - lo) / (hi - lo)

    records = []
    for seg in range(n_seg):
        if not seg_top[seg]:
            records.append(None)
            continue
        best = None
        for s, i, frame in seg_top[seg]:
            det = detect_face(detector, frame)
            if det is None:
                continue
            bbox, pts = det
            align = alignment_from_landmarks(pts) if pts is not None else center_alignment(bbox, frame.shape)
            score = w_sharp * norm(s) + w_align * align
            if best is None or score > best["score"]:
                best = dict(frame=frame, idx=i, sharp=s, align=align, bbox=bbox, score=score, face=True)
        if best is None:                                 # fallback: frame pertama segmen
            s, i, frame = seg_first[seg]
            best = dict(frame=frame, idx=i, sharp=s, align=0.0, bbox=None, score=w_sharp * norm(s), face=False)
        records.append(dict(seg=seg, frame_idx=int(best["idx"]), face_found=bool(best["face"]),
                            score=float(best["score"]), duplicated=False,
                            face=jpeg_roundtrip(crop_face(best["frame"], best["bbox"], img_size), jpeg_q)))

    valid = [r for r in records if r is not None]
    if not valid:
        return None
    last = None
    for seg in range(n_seg):                      # duplikasi frame terakhir jika segmen kosong
        if records[seg] is None:
            records[seg] = dict(last, seg=seg, duplicated=True) if last else dict(valid[0], seg=seg, duplicated=True)
        last = records[seg]
    return records


# ===========================================
# Emotion (c018) & ArcFace (c020)
# ===========================================

def analyze_emotion(img_bgr):
    try:
        from deepface import DeepFace
        res = DeepFace.analyze(img_path=img_bgr, actions=["emotion"], enforce_detection=False,
                               detector_backend="skip", silent=True)
        res = res[0] if isinstance(res, list) else res
        vec = np.array([res["emotion"][k] for k in EMOTION_ORDER], dtype=np.float32)
        return vec / max(float(vec.sum()), 1e-8), True
    except Exception:
        return NEUTRAL.copy(), False


def arcface_embedding(img_bgr):
    try:
        from deepface import DeepFace
        res = DeepFace.represent(img_path=img_bgr, model_name="ArcFace", enforce_detection=False, detector_backend="skip")
        res = res[0] if isinstance(res, list) else res
        vec = np.asarray(res["embedding"], dtype=np.float32)
        return vec / max(float(np.linalg.norm(vec)), 1e-8), True
    except Exception:
        return np.zeros(512, dtype=np.float32), False


# ===========================================
# Pipeline
# ===========================================

def to_tensor_array(img_rgb, mean, std):
    """RGB uint8 [H,W,3] -> float32 [3,H,W] dinormalisasi ImageNet (c030 to_tensor)"""
    arr = (np.asarray(img_rgb, dtype=np.float32) / 255.0).transpose(2, 0, 1)
    return (arr - np.asarray(mean, np.float32).reshape(3, 1, 1)) / np.asarray(std, np.float32).reshape(3, 1, 1)


class VideoPreprocessor:
    """Video -> input PersonalityModel (numpy; diubah ke tensor oleh service)"""

    def __init__(self, detector, settings: Optional[Dict[str, Any]] = None, use_arcface: bool = False,
                 mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225),
                 emotion_fn: Callable = analyze_emotion, arcface_fn: Callable = arcface_embedding):
        self.detector = detector
        self.settings = dict(DEFAULT_SETTINGS, **{k: v for k, v in (settings or {}).items() if k in DEFAULT_SETTINGS})
        self.use_arcface = use_arcface
        self.mean, self.std = mean, std
        self.emotion_fn, self.arcface_fn = emotion_fn, arcface_fn

    def __call__(self, video_path) -> Dict[str, Any]:
        records = select_best_frames(video_path, self.detector, self.settings)
        if records is None:
            raise ValueError("cannot read video")
        faces_bgr = [r["face"] for r in records]
        emotion = np.stack([self.emotion_fn(f)[0] for f in faces_bgr]).astype(np.float32)
        if self.use_arcface:
            arcface = np.stack([self.arcface_fn(f)[0] for f in faces_bgr]).astype(np.float32)
        else:
            arcface = np.zeros((len(faces_bgr), 512), np.float32)
        images = np.stack([to_tensor_array(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), self.mean, self.std) for f in faces_bgr])
        return dict(images=images[None], emotion=emotion[None], arcface=arcface[None],
                    faces_found=int(sum(r["face_found"] for r in records)),
                    frame_idx=[int(r["frame_idx"]) for r in records])

"""
Personality Service
===================
Service untuk prediksi Big Five personality dari video

Model (bundle .pth dari notebook Kaggle, §2.10) di-load secara lazy pada request
pertama, sehingga `python main.py` tetap cepat dan endpoint GPA tetap jalan
walaupun file model / torch belum tersedia.

Output = kelas kuartil per trait relatif terhadap populasi training
(3 kelas: low < Q1, medium Q1-Q3, high > Q3), BUKAN skor kontinu dan BUKAN asesmen klinis.
"""

import os
import threading
from pathlib import Path
from typing import Any, Dict, Optional

from config import get_config


SYNTHETIC_WARNING = "Smoke model: dilatih dengan label acak (sintetis), prediksi TIDAK bermakna. Hanya untuk tes wiring."


class ModelNotAvailable(Exception):
    """Model file tidak ada atau dependency ML belum terinstall"""


class PersonalityService:
    """Service singleton untuk Big Five prediction"""

    def __init__(self, model_path: Optional[str] = None, device: Optional[str] = None):
        cfg = get_config()
        self.model_path = Path(model_path or cfg.PERSONALITY_MODEL_PATH)
        self.device_setting = device or cfg.ML_DEVICE
        self.model = None
        self.meta: Optional[Dict[str, Any]] = None
        self.preprocessor = None
        self.device = None
        self.detector_name = None
        self.emotion_available = None
        self._lock = threading.Lock()

    @property
    def is_loaded(self) -> bool:
        return self.model is not None

    def load(self):
        """Load bundle, model dan preprocessor (sekali saja, thread-safe)"""
        if self.model is not None:
            return
        with self._lock:
            if self.model is not None:
                return
            if not self.model_path.exists():
                raise ModelNotAvailable(f"Model file tidak ditemukan: {self.model_path}")
            try:
                import torch
                from app.ml.bigfive.model import load_bundle
                from app.ml.bigfive.preprocess import VideoPreprocessor, create_detector
            except ImportError as error:
                raise ModelNotAvailable(f"Dependency ML belum terinstall: {error}") from error

            threads = os.getenv('TORCH_NUM_THREADS')
            if threads:
                torch.set_num_threads(int(threads))
            if self.device_setting == 'auto':
                self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
            else:
                self.device = self.device_setting

            model, meta = load_bundle(self.model_path, self.device)
            pre = meta.get("preprocess", {})
            try:
                detector, detector_name = create_detector(pre.get("face_detector"), self.device)
            except RuntimeError as error:
                raise ModelNotAvailable(str(error)) from error
            if pre.get("face_detector") and detector_name != pre.get("face_detector"):
                print(f"WARNING: training memakai detector '{pre.get('face_detector')}', backend memakai '{detector_name}'.")
            try:
                import deepface  # noqa: F401
                self.emotion_available = True
            except ImportError:
                self.emotion_available = False
                print("WARNING: deepface tidak terinstall -> emotion selalu 'neutral', prediksi akan bergeser.")
            if meta.get("synthetic_labels"):
                print("WARNING: model dilatih dengan label SINTETIS -> hanya untuk tes wiring, jangan di-deploy.")

            self.preprocessor = VideoPreprocessor(
                detector, settings=pre, use_arcface=bool(meta["config"].get("arcface")),
                mean=meta.get("imagenet_mean", (0.485, 0.456, 0.406)), std=meta.get("imagenet_std", (0.229, 0.224, 0.225)),
            )
            self.detector_name = detector_name
            self.meta = meta
            self.model = model

    @property
    def model_version(self) -> str:
        m = self.meta
        return f"stage{m['stage']:02d}-{m.get('data_tag', 'unknown')}-v{m['format_version']}"

    @property
    def warning(self) -> Optional[str]:
        return SYNTHETIC_WARNING if self.meta.get('synthetic_labels') else None

    def info(self) -> Dict[str, Any]:
        """Metadata model (tanpa state_dict)"""
        self.load()
        m = self.meta
        return {
            'model_version': self.model_version,
            'warning': self.warning,
            'stage': m['stage'],
            'config': m['config'],
            'traits': m['traits'],
            'n_classes': m['n_classes'],
            'class_names': m['class_names'],
            'class_ranges': m.get('class_ranges'),
            'quartiles': m.get('quartiles'),
            'preprocess': m.get('preprocess'),
            'metrics': m.get('metrics'),
            'data_tag': m.get('data_tag'),
            'synthetic_labels': bool(m.get('synthetic_labels')),
            'versions': m.get('versions'),
            'exported_at': m.get('exported_at'),
            'device': self.device,
            'face_detector': self.detector_name,
            'emotion_available': self.emotion_available,
        }

    def predict(self, video_path) -> Dict[str, Any]:
        """
        Predict Big Five dari satu file video

        Raises:
            ModelNotAvailable: model belum tersedia
            ValueError: video tidak bisa dibaca
        """
        self.load()
        import torch

        inputs = self.preprocessor(video_path)
        with torch.inference_mode():
            out = self.model(torch.from_numpy(inputs['images']).to(self.device),
                             torch.from_numpy(inputs['emotion']).to(self.device),
                             torch.from_numpy(inputs['arcface']).to(self.device))
            probs = torch.softmax(out['tar_logits'].float(), -1)[0].cpu().numpy()      # [T, C]
            frame_w = out['frame_w']

        class_names = self.meta['class_names']
        traits = {}
        for t, trait in enumerate(self.meta['traits']):
            c = int(probs[t].argmax())
            traits[trait] = {
                'class': c,
                'label': class_names[c],
                'confidence': round(float(probs[t, c]), 4),
                'probabilities': {name: round(float(p), 4) for name, p in zip(class_names, probs[t])},
            }

        return {
            'model_version': self.model_version,
            'synthetic_labels': bool(self.meta.get('synthetic_labels')),
            'warning': self.warning,
            'faces_found': inputs['faces_found'],
            'n_frames': len(inputs['frame_idx']),
            'frame_idx': inputs['frame_idx'],
            'frame_weights': None if frame_w is None else [round(float(w), 4) for w in frame_w[0].cpu()],
            'traits': traits,
        }


# Singleton instance
personality_service = PersonalityService()

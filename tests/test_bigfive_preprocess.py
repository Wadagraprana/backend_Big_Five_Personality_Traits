"""
Test preprocessing Big Five (numpy + OpenCV saja, detector & emotion di-mock)
"""

import cv2
import numpy as np
import pytest

from app.ml.bigfive.preprocess import VideoPreprocessor, select_best_frames, DEFAULT_SETTINGS

N_FRAMES_VIDEO = 60


class FakeDetector:
    """Wajah di tengah frame, kecuali frame >= no_face_from (meniru segmen tanpa wajah)"""

    def __init__(self, no_face_from=None):
        self.no_face_from = no_face_from
        self.calls = 0

    def detect(self, rgb, landmarks=True):
        self.calls += 1
        frame_no = int(rgb[0, 0, 0])            # nomor frame ditulis di pixel (0,0)
        if self.no_face_from is not None and frame_no >= self.no_face_from:
            return None, None, None
        h, w = rgb.shape[:2]
        box = np.array([[w * 0.3, h * 0.2, w * 0.7, h * 0.8]])
        pts = np.array([[[w * 0.4, h * 0.4], [w * 0.6, h * 0.4], [w * 0.5, h * 0.5], [w * 0.42, h * 0.65], [w * 0.58, h * 0.65]]])
        return box, np.array([0.99]), pts


@pytest.fixture
def video(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 30, (320, 240))
    rng = np.random.default_rng(0)
    for i in range(N_FRAMES_VIDEO):
        frame = rng.integers(0, 255, (240, 320, 3), dtype=np.uint8)
        frame[:16, :16] = i                     # blok seragam agar nomor frame selamat dari kompresi
        writer.write(frame)
    writer.release()
    return path


def fake_emotion(img):
    return np.full(7, 1 / 7, np.float32), True


def test_five_crops_with_faces(video):
    pre = VideoPreprocessor(FakeDetector(), emotion_fn=fake_emotion)
    out = pre(video)
    assert out['images'].shape == (1, 5, 3, 224, 224)
    assert out['emotion'].shape == (1, 5, 7)
    assert out['arcface'].shape == (1, 5, 512)
    assert out['images'].dtype == np.float32
    assert out['faces_found'] == 5
    assert len(out['frame_idx']) == 5
    assert all(0 <= i < N_FRAMES_VIDEO and i % DEFAULT_SETTINGS['frame_stride'] == 0 for i in out['frame_idx'])
    assert out['frame_idx'] == sorted(out['frame_idx'])
    assert np.allclose(out['arcface'], 0)


def test_segment_without_face_falls_back_to_first_frame(video):
    # segmen 4 = frame 48..59; dengan stride 5 yang diambil hanya frame 50 dan 55 -> keduanya tanpa wajah
    records = select_best_frames(video, FakeDetector(no_face_from=49), DEFAULT_SETTINGS)
    assert [r['face_found'] for r in records] == [True, True, True, True, False]
    assert records[4]['frame_idx'] == 50           # fallback = frame pertama segmen
    assert records[4]['face'].shape == (224, 224, 3)


def test_unreadable_video_raises(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(ValueError):
        VideoPreprocessor(FakeDetector(), emotion_fn=fake_emotion)(bad)

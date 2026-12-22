"""
Test endpoint Big Five (service di-mock, tidak butuh torch / model file)
"""

import io
import os

import pytest

from app import create_app
from app.ml.personality_service import personality_service, ModelNotAvailable
from config import DevelopmentConfig


@pytest.fixture
def client(tmp_path):
    class TestConfig(DevelopmentConfig):
        TESTING = True
        UPLOAD_FOLDER = str(tmp_path)

    app = create_app(TestConfig)
    return app.test_client()


def _video(name="clip.mp4"):
    return {'video': (io.BytesIO(b"fake video bytes"), name)}


def test_missing_file_returns_400(client):
    res = client.post('/api/predict/personality', data={}, content_type='multipart/form-data')
    assert res.status_code == 400
    assert res.get_json()['success'] is False


def test_wrong_extension_returns_400(client):
    res = client.post('/api/predict/personality', data=_video("notes.txt"), content_type='multipart/form-data')
    assert res.status_code == 400


def test_model_missing_returns_503(client, monkeypatch, tmp_path):
    def raise_missing(path):
        raise ModelNotAvailable("Model file tidak ditemukan")
    monkeypatch.setattr(personality_service, 'predict', raise_missing)
    res = client.post('/api/predict/personality', data=_video(), content_type='multipart/form-data')
    assert res.status_code == 503
    assert os.listdir(tmp_path) == []


def test_unreadable_video_returns_422(client, monkeypatch):
    def raise_unreadable(path):
        raise ValueError("cannot read video")
    monkeypatch.setattr(personality_service, 'predict', raise_unreadable)
    res = client.post('/api/predict/personality', data=_video(), content_type='multipart/form-data')
    assert res.status_code == 422


def test_success_returns_200_and_deletes_upload(client, monkeypatch, tmp_path):
    seen = {}

    def fake_predict(path):
        seen['path'] = path
        assert os.path.exists(path)
        return {'model_version': 'stage07-kaggle-v1', 'traits': {'openness': {'class': 2, 'label': 'high'}}}

    monkeypatch.setattr(personality_service, 'predict', fake_predict)
    res = client.post('/api/predict/personality', data=_video("Clip.MP4"), content_type='multipart/form-data')
    body = res.get_json()
    assert res.status_code == 200
    assert body['success'] is True
    assert body['data']['traits']['openness']['label'] == 'high'
    assert seen['path'].endswith('.mp4')
    assert not os.path.exists(seen['path'])


def test_info_model_missing_returns_503(client, monkeypatch):
    def raise_missing():
        raise ModelNotAvailable("Model file tidak ditemukan")
    monkeypatch.setattr(personality_service, 'info', raise_missing)
    assert client.get('/api/predict/personality/info').status_code == 503


def test_gpa_endpoint_still_works(client):
    res = client.post('/api/predict/gpa', json={'study_hours': 20, 'attendance_rate': 85})
    assert res.status_code == 200

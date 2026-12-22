"""
Personality Controller
======================
Controller untuk Big Five personality prediction endpoints

Handle upload video dan request info model.
"""

import os
import uuid

from flask import current_app, request
from werkzeug.utils import secure_filename

from app.api import api_bp
from app.ml.personality_service import personality_service, ModelNotAvailable
from app.utils.response import success_response, error_response


def _video_extension(filename: str):
    """Return ekstensi (lowercase, tanpa titik) jika diizinkan, else None"""
    name = secure_filename(filename or '')
    if '.' not in name:
        return None
    ext = name.rsplit('.', 1)[1].lower()
    return ext if ext in current_app.config['ALLOWED_VIDEO_EXTENSIONS'] else None


@api_bp.route('/predict/personality', methods=['POST'])
def predict_personality():
    """
    Predict Big Five personality dari video wajah

    POST /api/predict/personality

    Request Body (multipart/form-data):
        video: file .mp4 / .webm / .mov / .avi

    Response:
        200: Prediction result (kelas low/medium/high per trait)
        400: File tidak ada / ekstensi salah
        413: File terlalu besar
        422: Video tidak bisa dibaca
        503: Model belum tersedia

    Example:
        curl -X POST http://localhost:5000/api/predict/personality \\
             -F "video=@clip.mp4"
    """
    file = request.files.get('video')
    if file is None or not file.filename:
        return error_response(
            message="Field 'video' (multipart/form-data) wajib diisi",
            status_code=400
        )

    ext = _video_extension(file.filename)
    if ext is None:
        allowed = ', '.join(sorted(current_app.config['ALLOWED_VIDEO_EXTENSIONS']))
        return error_response(
            message=f"Format video tidak didukung (gunakan: {allowed})",
            status_code=400
        )

    upload_dir = current_app.config['UPLOAD_FOLDER']
    os.makedirs(upload_dir, exist_ok=True)
    path = os.path.join(upload_dir, f"{uuid.uuid4().hex}.{ext}")

    try:
        file.save(path)
        result = personality_service.predict(path)
        return success_response(
            data=result,
            message="Prediksi kepribadian berhasil"
        )

    except ModelNotAvailable as e:
        return error_response(
            message=f"Model belum tersedia: {e}",
            status_code=503
        )

    except ValueError as e:
        return error_response(
            message=f"Video tidak bisa diproses: {e}",
            status_code=422
        )

    except Exception as e:
        current_app.logger.exception("Personality prediction failed")
        return error_response(
            message="Gagal melakukan prediksi kepribadian",
            status_code=500
        )

    finally:
        if os.path.exists(path):
            os.remove(path)


@api_bp.route('/predict/personality/info', methods=['GET'])
def personality_info():
    """
    Info model Big Five (stage, kelas, traits, metrics, versions)

    GET /api/predict/personality/info

    Response:
        200: Model metadata
        503: Model belum tersedia
    """
    try:
        return success_response(
            data=personality_service.info(),
            message="Info model berhasil diambil"
        )

    except ModelNotAvailable as e:
        return error_response(
            message=f"Model belum tersedia: {e}",
            status_code=503
        )

    except Exception as e:
        current_app.logger.exception("Loading personality model failed")
        return error_response(
            message="Gagal memuat model",
            status_code=500
        )

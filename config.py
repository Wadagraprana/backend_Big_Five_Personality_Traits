"""
Configuration Module
====================
Konfigurasi aplikasi untuk berbagai environment
"""

import os
from datetime import timedelta
from dotenv import load_dotenv

load_dotenv()


class Config:
    """Base configuration"""

    # Application
    SECRET_KEY = os.getenv('SECRET_KEY', 'dev-secret-key')
    DEBUG = False

    # JWT Configuration
    JWT_SECRET_KEY = os.getenv('JWT_SECRET_KEY', 'jwt-secret-key')
    JWT_ACCESS_TOKEN_EXPIRES = timedelta(hours=1)
    JWT_REFRESH_TOKEN_EXPIRES = timedelta(days=30)

    # CORS
    CORS_ORIGINS = os.getenv('CORS_ORIGINS', '*').split(',')

    # Upload Configuration
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50 MB (upload video dari HP bisa besar)
    UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'uploads')
    ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'webm', 'mov', 'avi'}

    # ML Models Path
    ML_MODELS_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'ml_models')

    # Big Five Personality Model (bundle .pth dari notebook Kaggle)
    # Saat ini: smoke model (label sintetis). Ganti ke 'bigfive_stage07.pth' setelah run Kaggle dengan label asli.
    PERSONALITY_MODEL_PATH = os.getenv('PERSONALITY_MODEL_PATH', os.path.join(ML_MODELS_PATH, 'bigfive_stage01_synthetic.pth'))
    ML_DEVICE = os.getenv('ML_DEVICE', 'auto')  # auto | cpu | cuda

    # ===========================================
    # Database (Optional - uncomment jika perlu)
    # ===========================================
    # SQLALCHEMY_DATABASE_URI = os.getenv('DATABASE_URL', 'sqlite:///app.db')
    # SQLALCHEMY_TRACK_MODIFICATIONS = False


class DevelopmentConfig(Config):
    """Development configuration"""
    DEBUG = True


class ProductionConfig(Config):
    """Production configuration"""
    DEBUG = False
    SECRET_KEY = os.getenv('SECRET_KEY')
    JWT_SECRET_KEY = os.getenv('JWT_SECRET_KEY')


config = {
    'development': DevelopmentConfig,
    'production': ProductionConfig,
    'default': DevelopmentConfig
}


def get_config():
    """Get configuration based on FLASK_ENV"""
    env = os.getenv('FLASK_ENV', 'development')
    return config.get(env, config['default'])

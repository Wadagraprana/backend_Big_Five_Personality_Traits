"""
Application Factory
===================
Factory pattern untuk membuat instance Flask application
"""

from flask import Flask
from flask_cors import CORS
from flask_jwt_extended import JWTManager
from flask_marshmallow import Marshmallow

from config import get_config


# Extensions
jwt = JWTManager()
ma = Marshmallow()


def create_app(config_class=None):
    """Create Flask application"""
    app = Flask(__name__)

    # Load configuration
    if config_class is None:
        config_class = get_config()
    app.config.from_object(config_class)

    # Initialize extensions
    jwt.init_app(app)
    ma.init_app(app)
    CORS(app, origins=app.config.get('CORS_ORIGINS', '*'))

    # Register blueprints
    from app.api import api_bp
    app.register_blueprint(api_bp, url_prefix='/api')

    # Root & Health check
    @app.route('/')
    def index():
        return {
            'message': 'Welcome to Big Five Personality Traits API',
            'version': '1.0.0',
            'docs': '/api'
        }

    @app.route('/health')
    def health_check():
        return {'status': 'healthy', 'message': 'API is running'}

    # Register error handlers
    _register_error_handlers(app)

    return app


def _register_error_handlers(app):
    """Register error handlers"""
    from flask import jsonify

    @app.errorhandler(400)
    def bad_request(error):
        return jsonify({'success': False, 'message': 'Bad request'}), 400

    @app.errorhandler(404)
    def not_found(error):
        return jsonify({'success': False, 'message': 'Not found'}), 404

    @app.errorhandler(413)
    def too_large(error):
        limit_mb = app.config.get('MAX_CONTENT_LENGTH', 0) // (1024 * 1024)
        return jsonify({'success': False, 'message': f'File terlalu besar (maks {limit_mb} MB)'}), 413

    @app.errorhandler(500)
    def internal_error(error):
        return jsonify({'success': False, 'message': 'Internal server error'}), 500

from flask import Flask
from routes.predict_routes import predict_bp
from routes.history_routes import history_bp
from routes.analytics_routes import analytics_bp
from routes.settings_routes import settings_bp
from routes.v3_routes import v3_bp

def init_routes(app: Flask) -> None:
    """Registers all blueprints/routes with the Flask application instance."""
    app.register_blueprint(predict_bp)
    app.register_blueprint(history_bp)
    app.register_blueprint(analytics_bp)
    app.register_blueprint(settings_bp)
    app.register_blueprint(v3_bp)

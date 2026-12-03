from flask import Flask
from flask_cors import CORS
from config import Config
from routes import init_routes
from services.model_service import ModelService
from utils.logger import get_logger

logger = get_logger(__name__)

def create_app() -> Flask:
    """
    Application factory method to configure and return the Flask application.
    
    Loads configuration settings, initializes the AI inference model, 
    warms up the model graphs, registers CORS policies, and sets up routes.
    """
    logger.info("Starting VioDetect Sentinel API Server setup...")
    app = Flask(__name__)
    CORS(app) # Retains the same wildcard CORS setup as the original app.py
    
    # Initialize SQLite database schema
    from database.database import init_db
    init_db()
    
    # Initialize ModelService to build model structure, load weights, and warm up graphs
    logger.info("Initializing AI Model Engine...")
    _ = ModelService()
    
    # Register routes
    init_routes(app)
    
    logger.info("VioDetect Sentinel API setup complete.")
    return app

app = create_app()

if __name__ == '__main__':
    logger.info(f"Running backend server on {Config.HOST}:{Config.PORT}...")
    app.run(host=Config.HOST, port=Config.PORT, debug=Config.DEBUG)

import os
import tempfile
import base64
import cv2
import numpy as np
from flask import Blueprint, request, jsonify, Response
from werkzeug.utils import secure_filename
from services.video_service import VideoService
from services.prediction_service import PredictionService
from utils.logger import get_logger

logger = get_logger(__name__)
predict_bp = Blueprint('predict_bp', __name__)
prediction_service = PredictionService()

@predict_bp.route('/', methods=['GET'])
def home() -> Response:
    """Home status check API endpoint."""
    return jsonify({
        'status': 'active',
        'message': 'VioDetect Sentinel API is running. Use /predict for analysis.'
    })

@predict_bp.route('/predict', methods=['POST'])
def predict() -> Response:
    """API endpoint to upload and analyze a video file."""
    if 'file' not in request.files:
        logger.warning("Upload failed: No file parameter in request.")
        return jsonify({'error': 'No file part'}), 400
    
    file = request.files['file']
    if file.filename == '':
        logger.warning("Upload failed: Empty filename uploaded.")
        return jsonify({'error': 'No selected file'}), 400

    # Clean filename and save to a temporary location
    filename = secure_filename(file.filename)
    temp_dir = tempfile.gettempdir()
    temp_path = os.path.join(temp_dir, filename)
    file.save(temp_path)

    try:
        # Extract frames using VideoService
        frames = VideoService.extract_frames(temp_path)
        
        # Remove video temp file immediately after successful extraction to save space
        if os.path.exists(temp_path):
            os.remove(temp_path)
            
        # Get predictions using PredictionService
        result = prediction_service.predict_video(frames)
        logger.info(f"Video analysis complete. Result: {result}")
        
        # Automatically save to database history
        from services.history_service import HistoryService
        HistoryService.save_detection(
            filename=filename,
            primary_prediction=result['Primary Prediction'],
            detected_category=result['Detected Category'],
            confidence_score=result['Confidence Score']
        )
        
        # Trigger smart notification alerts
        from services.notification_service import NotificationService
        NotificationService.trigger_alerts(
            filename=filename,
            primary_prediction=result['Primary Prediction'],
            detected_category=result['Detected Category'],
            confidence_score=result['Confidence Score']
        )
        
        return jsonify(result)

    except ValueError as val_err:
        logger.warning(f"Validation error processing video: {val_err}")
        if os.path.exists(temp_path):
            os.remove(temp_path)
        return jsonify({'error': str(val_err)}), 400
        
    except Exception as e:
        logger.error(f"Internal error during video processing: {e}", exc_info=True)
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except Exception as e_remove:
                logger.error(f"Error removing temp file: {e_remove}")
        return jsonify({'error': str(e)}), 500

@predict_bp.route('/predict-frame', methods=['POST'])
def predict_frame() -> Response:
    """API endpoint to process a single base64 webcam frame."""
    data = request.json
    if not data or 'image' not in data:
        logger.warning("Frame prediction failed: No image data provided.")
        return jsonify({'error': 'No image data provided'}), 400
    
    try:
        # Decode base64 image payload
        image_data = data['image']
        if ',' in image_data:
            image_data = image_data.split(',')[1]
        
        img_bytes = base64.b64decode(image_data)
        nparr = np.frombuffer(img_bytes, np.uint8)
        frame = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if frame is None:
            logger.warning("Frame prediction failed: Decoded frame is empty.")
            return jsonify({'error': 'Invalid image data'}), 400
            
        # Import dynamic preprocess helper and process the frame
        from utils.image_utils import preprocess_frame
        processed_frame = preprocess_frame(frame)
        
        # Predict using prediction service
        result = prediction_service.predict_frame(processed_frame)
        
        # Automatically save to database history
        from services.history_service import HistoryService
        HistoryService.save_detection(
            filename="Live Webcam Frame",
            primary_prediction=result['Primary Prediction'],
            detected_category=result['Detected Category'],
            confidence_score=result['Confidence Score']
        )
        
        # Trigger smart notification alerts
        from services.notification_service import NotificationService
        NotificationService.trigger_alerts(
            filename="Live Webcam Frame",
            primary_prediction=result['Primary Prediction'],
            detected_category=result['Detected Category'],
            confidence_score=result['Confidence Score']
        )
        
        return jsonify(result)

    except Exception as e:
        logger.error(f"Internal error during frame processing: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

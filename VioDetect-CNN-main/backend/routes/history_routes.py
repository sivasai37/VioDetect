from flask import Blueprint, jsonify, Response
from services.history_service import HistoryService
from utils.logger import get_logger

logger = get_logger(__name__)
history_bp = Blueprint('history_bp', __name__)

@history_bp.route('/history', methods=['GET'])
def get_all_history() -> Response:
    """API endpoint to retrieve all predictions logs."""
    try:
        logs = HistoryService.get_all_detections()
        return jsonify(logs), 200
    except Exception as e:
        logger.error(f"Error querying history list: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

@history_bp.route('/history/<int:detection_id>', methods=['GET'])
def get_history_by_id(detection_id: int) -> Response:
    """API endpoint to retrieve a single prediction log."""
    try:
        log = HistoryService.get_detection_by_id(detection_id)
        if log is None:
            return jsonify({'error': f'Detection record ID {detection_id} not found.'}), 404
        return jsonify(log), 200
    except Exception as e:
        logger.error(f"Error querying history record {detection_id}: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

@history_bp.route('/history/<int:detection_id>', methods=['DELETE'])
def delete_history_by_id(detection_id: int) -> Response:
    """API endpoint to delete a single prediction log."""
    try:
        success = HistoryService.delete_detection(detection_id)
        if not success:
            return jsonify({'error': f'Detection record ID {detection_id} not found.'}), 404
        return jsonify({'message': f'Detection record {detection_id} deleted successfully.'}), 200
    except Exception as e:
        logger.error(f"Error deleting history record {detection_id}: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

@history_bp.route('/history', methods=['DELETE'])
def clear_all_history() -> Response:
    """API endpoint to delete all predictions logs."""
    try:
        HistoryService.clear_history()
        return jsonify({'message': 'All detection records deleted successfully.'}), 200
    except Exception as e:
        logger.error(f"Error clearing history table: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

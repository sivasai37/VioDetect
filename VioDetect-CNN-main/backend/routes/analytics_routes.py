from flask import Blueprint, jsonify, Response
from services.analytics_service import AnalyticsService
from utils.logger import get_logger

logger = get_logger(__name__)
analytics_bp = Blueprint('analytics_bp', __name__)

@analytics_bp.route('/analytics', methods=['GET'])
def get_analytics() -> Response:
    """API endpoint to query predictions analytics aggregated metrics."""
    try:
        data = AnalyticsService.get_dashboard_analytics()
        return jsonify(data), 200
    except Exception as e:
        logger.error(f"Error serving analytics endpoint: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

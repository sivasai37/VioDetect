"""
history_routes.py
=================
/history                 GET     all incidents, newest first (legacy keys + severity, legacy flag, file URLs)
/history                 DELETE  all rows, with their stored videos and snapshots
/history/<id>            GET     one incident (+ ground truth when it is a known UCF test video)
/history/<id>            DELETE  the row, its stored video and its snapshot, together
/history/<id>/video      GET     the stored upload (Range requests, so the player can seek)
/history/<id>/snapshot   GET     the peak-segment JPEG (approved 2026-12-06)

Phase 8.1: see services/incident_service.py.
"""

import mimetypes

from flask import Blueprint, Response, current_app, jsonify, send_file

from database.database import get_db_connection
from services.history_service import HistoryService
from services.incident_service import IncidentFiles, get_incident, get_row, list_incidents
from utils.logger import get_logger

logger = get_logger(__name__)
history_bp = Blueprint('history_bp', __name__)


def files() -> IncidentFiles:
    q = current_app.extensions["viodetect_v3"]["queue"]
    return IncidentFiles(q.upload_dir, q.snapshot_dir, q.db_path)


@history_bp.route('/history', methods=['GET'])
def get_all_history() -> Response:
    try:
        return jsonify(list_incidents(files())), 200
    except Exception as e:
        logger.error(f"Error querying history list: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@history_bp.route('/history/<int:detection_id>', methods=['GET'])
def get_history_by_id(detection_id: int) -> Response:
    try:
        inc = get_incident(detection_id, files())
        if inc is None:
            return jsonify({'error': f'Detection record ID {detection_id} not found.'}), 404
        return jsonify(inc), 200
    except Exception as e:
        logger.error(f"Error querying history record {detection_id}: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@history_bp.route('/history/<int:detection_id>/video', methods=['GET'])
def get_history_video(detection_id: int) -> Response:
    f = files()
    row = get_row(detection_id, f)
    video = f.video(row.get("job_id"), row.get("filename")) if row else None
    if video is None:
        return jsonify({'error': 'No stored video for this record'}), 404
    mime = mimetypes.guess_type(video.name)[0] or "application/octet-stream"
    return send_file(video, mimetype=mime, conditional=True)


@history_bp.route('/history/<int:detection_id>/snapshot', methods=['GET'])
def get_history_snapshot(detection_id: int) -> Response:
    f = files()
    row = get_row(detection_id, f)
    snap = f.snapshot(row.get("job_id")) if row else None
    if snap is None:
        return jsonify({'error': 'No snapshot for this record'}), 404
    return send_file(snap, mimetype="image/jpeg")


@history_bp.route('/history/<int:detection_id>', methods=['DELETE'])
def delete_history_by_id(detection_id: int) -> Response:
    """Deletes the row, then its stored video and snapshot (the user asked for them to go together)."""
    try:
        f = files()
        if not HistoryService.delete_detection(detection_id, db_path=f.db_path):
            return jsonify({'error': f'Detection record ID {detection_id} not found.'}), 404
        removed = f.delete_for(detection_id)
        logger.info(f"Deleted detection {detection_id} with {removed['videos']} video(s), "
                    f"{removed['snapshots']} snapshot(s).")
        return jsonify({'message': f'Detection record {detection_id} deleted successfully.',
                        'deleted_files': removed}), 200
    except Exception as e:
        logger.error(f"Error deleting history record {detection_id}: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500


@history_bp.route('/history', methods=['DELETE'])
def clear_all_history() -> Response:
    try:
        f = files()
        with get_db_connection(f.db_path) as conn:
            ids = [r[0] for r in conn.execute("SELECT id FROM detections").fetchall()]
        HistoryService.clear_history(db_path=f.db_path)
        removed = {"videos": 0, "snapshots": 0}
        for i in ids:
            for k, v in f.delete_for(i).items():
                removed[k] += v
        return jsonify({'message': 'All detection records deleted successfully.', 'deleted_files': removed}), 200
    except Exception as e:
        logger.error(f"Error clearing history table: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

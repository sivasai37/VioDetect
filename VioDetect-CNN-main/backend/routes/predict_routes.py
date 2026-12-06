"""
predict_routes.py
=================
The routes the current frontend calls, now served by the v3 models (Phase 7.5). TensorFlow is no longer
imported; the old CNN files stay in ``model/`` and ``services/{model,prediction}_service.py``.

* ``POST /predict``       runs **fast** mode through the job queue (so it never runs next to another GPU job),
                          waits for it and returns the old three keys plus ``v3`` (the full answer) and ``job_id``.
* ``POST /predict-frame`` returns 503 JSON until the rolling-buffer live mode is built (after Phase 7.6).
"""

import time

from flask import Blueprint, Response, jsonify

from routes.v3_routes import public_result, v3, validate_upload
from utils.logger import get_logger

logger = get_logger(__name__)
predict_bp = Blueprint('predict_bp', __name__)

PREDICT_WAIT_S = 1800          # /predict waits for its job (other uploads may be queued in front of it)


@predict_bp.route('/', methods=['GET'])
def home() -> Response:
    """Home status check API endpoint."""
    return jsonify({
        'status': 'active',
        'message': 'VioDetect Sentinel API is running. Use /predict (fast) or /api/v3/analyze (fast | accurate).'
    })


@predict_bp.route('/predict', methods=['POST'])
def predict():
    """Upload a video; answered by v3 fast mode, in the old response format (+ ``v3``, ``job_id``)."""
    f, name, err = validate_upload()
    if err:
        return err
    q = v3()["queue"]
    job_id = q.submit(f.save, name, "fast")
    t = time.time()
    while time.time() - t < PREDICT_WAIT_S:
        j = q.get(job_id)
        if j["status"] == "done":
            res = j["result"]
            body = dict(res["legacy"])
            body.update({"v3": public_result(res, job_id), "job_id": job_id})
            return jsonify(body)
        if j["status"] == "failed":
            status = 400 if (j["error"] or "").startswith("ValueError") else 500
            return jsonify({"error": j["error"], "job_id": job_id}), status
        time.sleep(0.25)
    return jsonify({"error": "Analysis is taking longer than expected; poll the job instead.",
                    "job_id": job_id, "poll": f"/api/v3/jobs/{job_id}"}), 504


@predict_bp.route('/predict-frame', methods=['POST'])
def predict_frame():
    """Live webcam frames: unavailable until the v3 rolling-buffer live mode is built."""
    return jsonify({
        'error': 'Live mode is being upgraded',
        'detail': 'Single-frame analysis was part of the old CNN model. The v3 models analyse video clips; '
                  'live mode will return with a rolling buffer. Upload a video instead.',
        'status': 'unavailable'
    }), 503

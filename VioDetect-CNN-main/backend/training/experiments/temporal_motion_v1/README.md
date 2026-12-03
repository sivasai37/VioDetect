# Temporal Motion Analysis Prototype (v1)

This directory contains an isolated, offline experimental prototype for evaluating temporal motion dynamics in **VioDetect-CNN**.

## Strict Safety Guarantees
- The production ResNet50 model (`best_cnn_model.h5`) and its backup are strictly untouched.
- The production inference pipeline ([`predict_routes.py`](file:///d:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/routes/predict_routes.py), [`video_service.py`](file:///d:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/services/video_service.py), [`prediction_service.py`](file:///d:/kiran/VioDetect-CNN-main/VioDetect-CNN-main/backend/services/prediction_service.py)) is completely unmodified.
- No packages or dependencies were installed; only built-in OpenCV (`cv2`) and NumPy are used.
- Motion measurements are kept strictly descriptive and decoupled from CNN classification. High motion alone is **never** interpreted as violence.

## Files
- `motion_analyzer.py`: Downsamples frames to $320 \times 240$, calculates frame-to-frame intensity deltas, active motion area, spatial $4 \times 4$ block variance, and temporal burstiness.
- `test_motion_diagnostic.py`: Runs comparative evaluation across known fighting and normal control videos.
- `temporal_motion_evaluation_report.json`: Machine-readable results of the comparative evaluation.

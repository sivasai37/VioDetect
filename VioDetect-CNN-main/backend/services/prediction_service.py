import numpy as np
from collections import Counter, deque
from typing import Dict, Any, List
from services.model_service import ModelService
from utils.constants import CLASS_NAMES
from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)

class PredictionService:
    def __init__(self) -> None:
        self.model_service = ModelService()
        # Keep a deque buffer of recent live predictions for smoothing (Webcam only)
        self._live_label_history: deque = deque(maxlen=Config.LIVE_SMOOTHING_HISTORY_LIMIT)

    def predict_video(self, frames: List[np.ndarray]) -> Dict[str, Any]:
        """
        Processes a list of frames, runs model predictions, and aggregates results.
        
        Args:
            frames (List[np.ndarray]): List of preprocessed video frames.
            
        Returns:
            Dict[str, Any]: Result containing primary prediction, category, and confidence.
        """
        frames_array = np.array(frames)
        predictions = self.model_service.predict(frames_array)
        
        # Calculate per-frame winners for logging
        frame_winners = [CLASS_NAMES[np.argmax(p)] for p in predictions]
        logger.info(f"Top predictions for 30 frames: {frame_winners}")
        
        # Top-3 Frame Probability Aggregation (Approved Candidate Integration)
        # Prevents temporal dilution of transient actions across 30 frames
        k = 3
        eff_k = min(k, predictions.shape[0])
        sorted_probs = np.sort(predictions, axis=0)[::-1]
        top_k_means = np.mean(sorted_probs[:eff_k, :], axis=0)
        total_sum = np.sum(top_k_means)
        norm_probs = top_k_means / total_sum if total_sum > 0 else np.full(len(CLASS_NAMES), 1.0 / len(CLASS_NAMES))

        predicted_class_idx = int(np.argmax(norm_probs))
        confidence = float(norm_probs[predicted_class_idx])
        label = CLASS_NAMES[predicted_class_idx]

        # Decision threshold refinement (NormalVideos override)
        normal_idx = CLASS_NAMES.index('NormalVideos')
        normal_score = float(norm_probs[normal_idx])

        if label != 'NormalVideos' and normal_score > Config.NORMAL_VIDEO_THRESHOLD_VIDEO:
            logger.info(f"Refining prediction: Initial {label} ({confidence:.2f}) -> NormalVideos ({normal_score:.2f})")
            label = 'NormalVideos'
            confidence = normal_score

        primary_prediction = "Violent" if label != "NormalVideos" else "Non-Violent"

        return {
            'Primary Prediction': primary_prediction,
            'Detected Category': label,
            'Confidence Score': round(float(confidence), 2)
        }

    def predict_frame(self, frame: np.ndarray) -> Dict[str, Any]:
        """
        Processes a single webcam frame, runs prediction, and applies temporal smoothing.
        
        Args:
            frame (np.ndarray): Single preprocessed frame.
            
        Returns:
            Dict[str, Any]: Smoothed frame prediction results.
        """
        # Model inference (expecting batch size of 1)
        prediction = self.model_service.predict(np.expand_dims(frame, axis=0))[0]
        
        predicted_class_idx = np.argmax(prediction)
        confidence = float(prediction[predicted_class_idx])
        label = CLASS_NAMES[predicted_class_idx]
        
        # Refinement logic
        normal_idx = CLASS_NAMES.index('NormalVideos')
        normal_score = prediction[normal_idx]
        
        if label != 'NormalVideos' and normal_score > Config.NORMAL_VIDEO_THRESHOLD_FRAME:
            label = 'NormalVideos'
            confidence = normal_score
            
        # Live smoothing: majority vote over last N frame labels
        self._live_label_history.append(label)
        majority_label, _ = Counter(self._live_label_history).most_common(1)[0]
        label = majority_label
        
        primary_prediction = "Violent" if label != "NormalVideos" else "Non-Violent"
        
        return {
            'Primary Prediction': primary_prediction,
            'Detected Category': label,
            'Confidence Score': round(float(confidence), 2)
        }

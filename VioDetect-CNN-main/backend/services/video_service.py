import cv2
import numpy as np
from typing import List
from utils.image_utils import preprocess_frame
from utils.logger import get_logger
from config import Config

logger = get_logger(__name__)

class VideoService:
    @staticmethod
    def extract_frames(video_path: str, num_frames_to_extract: int = Config.VIDEO_EXTRACTED_FRAMES) -> List[np.ndarray]:
        """
        Extracts a fixed number of preprocessed, evenly spaced frames from a video file.
        
        Args:
            video_path (str): File path of the video.
            num_frames_to_extract (int): Number of frames to retrieve. Defaults to 30.
            
        Returns:
            List[np.ndarray]: List of preprocessed frames.
            
        Raises:
            ValueError: If video cannot be opened or contains zero frames.
        """
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError("Unable to open the video file.")
            
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if total_frames == 0:
            cap.release()
            raise ValueError("Video contains zero frames.")

        logger.info(f"Extracting {num_frames_to_extract} frames from video (Total frames: {total_frames})...")
        
        # Determine frame skip intervals
        interval = max(1, total_frames // num_frames_to_extract)
        frames: List[np.ndarray] = []
        
        try:
            for i in range(num_frames_to_extract):
                frame_idx = i * interval
                if frame_idx >= total_frames:
                    break
                
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
                ret, frame = cap.read()
                if not ret:
                    break
                
                processed_frame = preprocess_frame(frame)
                frames.append(processed_frame)
        finally:
            cap.release()
            
        if not frames:
            raise ValueError("Could not extract any valid frames from the video.")
            
        return frames

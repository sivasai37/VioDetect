import cv2
import numpy as np
from tensorflow.keras.applications.resnet50 import preprocess_input

def preprocess_frame(frame: np.ndarray) -> np.ndarray:
    """
    Preprocess a single frame for the ResNet50 model using standard Keras preprocessing.
    
    Args:
        frame (np.ndarray): OpenCV BGR frame image.
        
    Returns:
        np.ndarray: Preprocessed RGB frame resized to 224x224 and scaled.
    """
    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    frame = cv2.resize(frame, (224, 224))
    # ResNet50 preprocess_input expects 0-255 range images
    frame = preprocess_input(frame.astype(np.float32))
    return frame

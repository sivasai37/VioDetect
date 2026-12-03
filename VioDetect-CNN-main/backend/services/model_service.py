import numpy as np
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.layers import GlobalAveragePooling2D, Dense, Dropout
from tensorflow.keras.models import Model
from config import Config
from utils.logger import get_logger

logger = get_logger(__name__)

class ModelService:
    _instance = None

    def __new__(cls):
        """Implement Singleton design pattern to prevent reloading model multiple times."""
        if cls._instance is None:
            cls._instance = super(ModelService, cls).__new__(cls)
            cls._instance._model = None
        return cls._instance

    def __init__(self) -> None:
        if self._model is None:
            self._load_model()

    def _build_model(self, num_classes: int = Config.NUM_CLASSES) -> Model:
        """Reconstruct the ResNet50-based architecture precisely."""
        logger.info("Building model architecture structure...")
        base_model = ResNet50(
            weights=None,  # Weights will be loaded from the H5 file
            include_top=False,
            input_shape=(224, 224, 3)
        )
        
        x = GlobalAveragePooling2D()(base_model.output)
        x = Dense(256, activation='relu')(x)
        x = Dropout(0.5)(x)
        output = Dense(num_classes, activation='softmax')(x)
        
        model = Model(inputs=base_model.input, outputs=output)
        return model

    def _load_model(self) -> None:
        """Load and warm up the reconstructed model weights."""
        logger.info(f"Loading weights from {Config.MODEL_PATH}...")
        try:
            self._model = self._build_model()
            self._model.load_weights(Config.MODEL_PATH)
            logger.info("Model weights loaded successfully.")
            self._warmup()
        except Exception as e:
            logger.warning(f"Error loading model weights normally: {e}. Retrying with partial match...")
            try:
                self._model = self._build_model()
                self._model.load_weights(Config.MODEL_PATH, by_name=True, skip_mismatch=True)
                logger.info("Model weights loaded with partial matches (by_name=True).")
                self._warmup()
            except Exception as e2:
                logger.error(f"Failed all weight loading attempts: {e2}")
                raise e2

    def _warmup(self) -> None:
        """Execute a dummy inference step to warm up TensorFlow execution graphs."""
        logger.info("Warming up the model...")
        dummy_input = np.zeros((1, 224, 224, 3))
        self._model.predict(dummy_input, verbose=0)
        logger.info("Model warmed up successfully and ready for inference.")

    def predict(self, input_data: np.ndarray) -> np.ndarray:
        """
        Execute prediction on a batch of preprocessed frames.
        
        Args:
            input_data (np.ndarray): Shape (BatchSize, 224, 224, 3) preprocessed frames.
            
        Returns:
            np.ndarray: Probability arrays for each class.
        """
        if self._model is None:
            raise RuntimeError("Model has not been initialized.")
        return self._model.predict(input_data, verbose=0)

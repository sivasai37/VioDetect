import sqlite3
from typing import List, Dict, Any, Optional
from database.database import get_db_connection
from database.models import Detection
from utils.logger import get_logger

logger = get_logger(__name__)

class HistoryService:
    V3_FIELDS = ("mode", "model_version", "decision_tier", "group_label", "top3_json", "timeline_json",
                 "duration_s", "processing_s")

    @staticmethod
    def save_detection(
        filename: str,
        primary_prediction: str,
        detected_category: str,
        confidence_score: float,
        db_path: Optional[str] = None,
        **v3_fields: Any
    ) -> Optional[int]:
        """
        Saves a successful prediction result into the database.
        
        Args:
            filename (str): Name of the file or stream indicator.
            primary_prediction (str): Outcome label (e.g. 'Violent' or 'Non-Violent').
            detected_category (str): Specific category classification class.
            confidence_score (float): Probability rating.
            
        Returns:
            Optional[int]: The auto-incremented ID of the inserted record, or None on failure.
        """
        unknown = set(v3_fields) - set(HistoryService.V3_FIELDS)
        if unknown:
            raise ValueError(f"unknown detection fields: {sorted(unknown)}")
        cols = ["filename", "primary_prediction", "detected_category", "confidence_score"] + list(v3_fields)
        values = [filename, primary_prediction, detected_category, confidence_score] + list(v3_fields.values())
        query = f"INSERT INTO detections ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})"
        try:
            with get_db_connection(db_path) as conn:
                cursor = conn.cursor()
                cursor.execute(query, values)
                conn.commit()
                last_id = cursor.lastrowid
                logger.info(f"Saved detection result to database (ID: {last_id}).")
                return last_id
        except sqlite3.Error as db_err:
            logger.error(f"Failed to write prediction result to SQLite: {db_err}", exc_info=True)
            return None

    @staticmethod
    def get_all_detections() -> List[Dict[str, Any]]:
        """
        Retrieves all logged predictions sorted by timestamp descending.
        
        Returns:
            List[Dict[str, Any]]: List of serialized Detection objects.
        """
        query = "SELECT id, filename, primary_prediction, detected_category, confidence_score, timestamp FROM detections ORDER BY timestamp DESC"
        results: List[Dict[str, Any]] = []
        try:
            with get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(query)
                rows = cursor.fetchall()
                for row in rows:
                    detection = Detection(
                        id=row['id'],
                        filename=row['filename'],
                        primary_prediction=row['primary_prediction'],
                        detected_category=row['detected_category'],
                        confidence_score=row['confidence_score'],
                        timestamp=row['timestamp']
                    )
                    results.append(detection.to_dict())
        except sqlite3.Error as db_err:
            logger.error(f"Failed to query detections history from SQLite: {db_err}", exc_info=True)
        return results

    @staticmethod
    def get_detection_by_id(detection_id: int) -> Optional[Dict[str, Any]]:
        """
        Retrieves a single logged detection by its database ID.
        
        Args:
            detection_id (int): Primary key ID.
            
        Returns:
            Optional[Dict[str, Any]]: Serialized Detection dictionary if found, else None.
        """
        query = "SELECT id, filename, primary_prediction, detected_category, confidence_score, timestamp FROM detections WHERE id = ?"
        try:
            with get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(query, (detection_id,))
                row = cursor.fetchone()
                if row:
                    detection = Detection(
                        id=row['id'],
                        filename=row['filename'],
                        primary_prediction=row['primary_prediction'],
                        detected_category=row['detected_category'],
                        confidence_score=row['confidence_score'],
                        timestamp=row['timestamp']
                    )
                    return detection.to_dict()
        except sqlite3.Error as db_err:
            logger.error(f"Failed to query detection by ID {detection_id}: {db_err}", exc_info=True)
        return None

    @staticmethod
    def delete_detection(detection_id: int) -> bool:
        """
        Deletes a single logged record from database history by ID.
        
        Args:
            detection_id (int): Primary key ID.
            
        Returns:
            bool: True if row was deleted, False if no matching record was found or on error.
        """
        check_query = "SELECT 1 FROM detections WHERE id = ?"
        delete_query = "DELETE FROM detections WHERE id = ?"
        try:
            with get_db_connection() as conn:
                cursor = conn.cursor()
                # Check existence
                cursor.execute(check_query, (detection_id,))
                if not cursor.fetchone():
                    logger.warning(f"Delete requested for non-existing detection record ID: {detection_id}")
                    return False
                
                cursor.execute(delete_query, (detection_id,))
                conn.commit()
                logger.info(f"Deleted detection record ID: {detection_id}")
                return True
        except sqlite3.Error as db_err:
            logger.error(f"Failed to delete record ID {detection_id}: {db_err}", exc_info=True)
            return False

    @staticmethod
    def clear_history() -> None:
        """
        Truncates the detections table, wiping all stored history database records.
        """
        query = "DELETE FROM detections"
        try:
            with get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute(query)
                conn.commit()
                # Also reset SQLite sequence to clean auto-increment indices
                cursor.execute("DELETE FROM sqlite_sequence WHERE name='detections'")
                conn.commit()
            logger.info("Cleared entire predictions database history.")
        except sqlite3.Error as db_err:
            logger.error(f"Failed to wipe detections table: {db_err}", exc_info=True)
            raise db_err

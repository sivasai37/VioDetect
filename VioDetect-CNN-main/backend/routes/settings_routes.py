from flask import Blueprint, jsonify, request, Response
from database.database import get_db_connection
from utils.logger import get_logger
import sqlite3

logger = get_logger(__name__)
settings_bp = Blueprint('settings_bp', __name__)

@settings_bp.route('/settings', methods=['GET'])
def get_settings() -> Response:
    """Retrieves the system notification settings."""
    try:
        with get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                SELECT email_enabled, telegram_enabled, browser_enabled, confidence_threshold, email_receiver, telegram_chat_id 
                FROM settings 
                WHERE id = 1
            """)
            row = cursor.fetchone()
            
        if not row:
            return jsonify({'error': 'Settings record not found'}), 404
            
        # Convert sqlite row to dict
        settings_dict = {
            'email_enabled': bool(row['email_enabled']),
            'telegram_enabled': bool(row['telegram_enabled']),
            'browser_enabled': bool(row['browser_enabled']),
            'confidence_threshold': float(row['confidence_threshold']),
            'email_receiver': row['email_receiver'] or '',
            'telegram_chat_id': row['telegram_chat_id'] or ''
        }
        return jsonify(settings_dict), 200
        
    except Exception as e:
        logger.error(f"Error fetching system settings: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

@settings_bp.route('/settings', methods=['POST'])
def update_settings() -> Response:
    """Updates the system notification settings."""
    try:
        data = request.json or {}
        
        email_enabled = 1 if data.get('email_enabled') else 0
        telegram_enabled = 1 if data.get('telegram_enabled') else 0
        browser_enabled = 1 if data.get('browser_enabled') else 0
        confidence_threshold = float(data.get('confidence_threshold', 0.75))
        email_receiver = str(data.get('email_receiver', '')).strip()
        telegram_chat_id = str(data.get('telegram_chat_id', '')).strip()
        
        with get_db_connection() as conn:
            cursor = conn.cursor()
            cursor.execute("""
                UPDATE settings
                SET email_enabled = ?, 
                    telegram_enabled = ?, 
                    browser_enabled = ?, 
                    confidence_threshold = ?, 
                    email_receiver = ?, 
                    telegram_chat_id = ?
                WHERE id = 1
            """, (email_enabled, telegram_enabled, browser_enabled, confidence_threshold, email_receiver, telegram_chat_id))
            conn.commit()
            
        logger.info("Notification settings successfully updated in database.")
        return jsonify({'message': 'Settings updated successfully'}), 200
        
    except Exception as e:
        logger.error(f"Error updating system settings: {e}", exc_info=True)
        return jsonify({'error': str(e)}), 500

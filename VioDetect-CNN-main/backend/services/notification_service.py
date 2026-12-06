import smtplib
import urllib.request
import urllib.parse
import json
import threading
import sqlite3
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart
from datetime import datetime
from config import Config
from database.database import get_db_connection
from utils.logger import get_logger

logger = get_logger(__name__)

class NotificationService:
    @classmethod
    def trigger_alerts(cls, filename: str, primary_prediction: str, detected_category: str, confidence_score: float,
                       respect_settings_threshold: bool = True) -> None:
        """
        Asynchronously triggers email and/or Telegram notification alerts 
        based on active settings and thresholds.
        """
        # Run in a background thread to prevent blocking the prediction REST API response.
        thread = threading.Thread(
            target=cls._process_alerts,
            args=(filename, primary_prediction, detected_category, confidence_score, respect_settings_threshold)
        )
        thread.daemon = True
        thread.start()

    @classmethod
    def _process_alerts(cls, filename: str, primary_prediction: str, detected_category: str, confidence_score: float,
                        respect_settings_threshold: bool = True) -> None:
        logger.info(f"[DEBUG ALERT] Prediction received - File: {filename}, Primary: {primary_prediction}, Category: {detected_category}, Confidence: {confidence_score:.4f}")
        
        if primary_prediction != "Violent":
            logger.info(f"[DEBUG ALERT] Skipping alert trigger: Primary Prediction is not 'Violent' (was '{primary_prediction}')")
            return

        try:
            logger.info("[DEBUG ALERT] Loading notification settings from SQLite...")
            # 1. Fetch current settings from database
            with get_db_connection() as conn:
                cursor = conn.cursor()
                cursor.execute("""
                    SELECT email_enabled, telegram_enabled, browser_enabled, confidence_threshold, email_receiver, telegram_chat_id 
                    FROM settings 
                    WHERE id = 1
                """)
                settings = cursor.fetchone()

            if not settings:
                logger.warning("[DEBUG ALERT] No settings row found in database. Skipping alerts.")
                return

            threshold = float(settings["confidence_threshold"])
            email_enabled = int(settings["email_enabled"])
            telegram_enabled = int(settings["telegram_enabled"])
            browser_enabled = int(settings["browser_enabled"])
            email_receiver = settings["email_receiver"]
            telegram_chat_id = settings["telegram_chat_id"]

            logger.info(f"[DEBUG ALERT] Settings Loaded - Email: {email_enabled} (to: {email_receiver}), Telegram: {telegram_enabled} (chat: {telegram_chat_id}), Browser: {browser_enabled}, Threshold: {threshold:.4f}")

            # Check if prediction confidence meets threshold
            # v3 fast mode is gated by its validated binary threshold instead (respect_settings_threshold=False)
            if respect_settings_threshold and confidence_score < threshold:
                logger.info(f"[DEBUG ALERT] Confidence score {confidence_score:.4f} is below threshold {threshold:.4f}. Alerts skipped.")
                return

            logger.info(f"[DEBUG ALERT] Threshold passed: {confidence_score:.4f} >= {threshold:.4f}. Triggering notifications...")
            timestamp_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

            # 2. Dispatch Email alert
            if email_enabled == 1:
                if email_receiver:
                    logger.info(f"[DEBUG ALERT] Sending email alert to receiver: {email_receiver}...")
                    cls._send_email(
                        receiver=email_receiver,
                        filename=filename,
                        category=detected_category,
                        confidence=confidence_score,
                        timestamp=timestamp_str
                    )
                else:
                    logger.warning("[DEBUG ALERT] Email notifications enabled, but recipient address is empty.")

            # 3. Dispatch Telegram alert
            if telegram_enabled == 1:
                if telegram_chat_id:
                    logger.info(f"[DEBUG ALERT] Sending Telegram bot message to chat: {telegram_chat_id}...")
                    cls._send_telegram(
                        chat_id=telegram_chat_id,
                        filename=filename,
                        category=detected_category,
                        confidence=confidence_score,
                        timestamp=timestamp_str
                    )
                else:
                    logger.warning("[DEBUG ALERT] Telegram notifications enabled, but Chat ID is empty.")

        except Exception as e:
            logger.error(f"[DEBUG ALERT] Error processing notification alerts: {e}", exc_info=True)

    @classmethod
    def _send_email(cls, receiver: str, filename: str, category: str, confidence: float, timestamp: str) -> None:
        """Sends a warning alert email via SMTP client configuration."""
        if not Config.SMTP_USERNAME or not Config.SMTP_PASSWORD:
            logger.warning("SMTP credentials are not configured. Skipping email notification.")
            return

        try:
            msg = MIMEMultipart()
            msg["From"] = Config.SMTP_USERNAME
            msg["To"] = receiver
            msg["Subject"] = "🚨 AI Surveillance Threat Alert - Violence Detected"

            body = f"""AI Surveillance Alert

Threat Assessment: Violence Detected
Category: {category}
Confidence Score: {confidence * 100:.1f}%
Source: {"Live Webcam Feed" if "Webcam" in filename else "Video File Upload"}
Filename: {filename}
Timestamp: {timestamp}
"""
            msg.attach(MIMEText(body, "plain"))

            # Start connection
            server = smtplib.SMTP(Config.SMTP_SERVER, Config.SMTP_PORT)
            server.starttls()
            server.login(Config.SMTP_USERNAME, Config.SMTP_PASSWORD)
            server.sendmail(Config.SMTP_USERNAME, receiver, msg.as_string())
            server.quit()
            logger.info(f"Notification email alert successfully sent to: {receiver}")

        except Exception as e:
            logger.error(f"Failed to dispatch alert email to {receiver}: {e}", exc_info=True)

    @classmethod
    def _send_telegram(cls, chat_id: str, filename: str, category: str, confidence: float, timestamp: str) -> None:
        """Sends a warning alert message via Telegram Bot API."""
        if not Config.TELEGRAM_BOT_TOKEN:
            logger.warning("Telegram Bot Token is not configured. Skipping Telegram notification.")
            return

        try:
            source = "Live Webcam Feed" if "Webcam" in filename else "Video File Upload"
            text_message = (
                f"🚨 *Violence Detected*\n\n"
                f"• *Category*: {category}\n"
                f"• *Confidence*: {confidence * 100:.1f}%\n"
                f"• *Source*: {source}\n"
                f"• *Filename*: {filename}\n"
                f"• *Timestamp*: {timestamp}"
            )

            url = f"https://api.telegram.org/bot{Config.TELEGRAM_BOT_TOKEN}/sendMessage"
            payload = {
                "chat_id": chat_id,
                "text": text_message,
                "parse_mode": "Markdown"
            }
            
            data = json.dumps(payload).encode("utf-8")
            req = urllib.request.Request(
                url,
                data=data,
                headers={"Content-Type": "application/json"},
                method="POST"
            )

            with urllib.request.urlopen(req, timeout=5) as response:
                res_data = json.loads(response.read().decode("utf-8"))
                if res_data.get("ok"):
                    logger.info(f"Telegram notification alert successfully sent to chat {chat_id}")
                else:
                    logger.error(f"Telegram API responded with error: {res_data}")

        except Exception as e:
            logger.error(f"Failed to dispatch Telegram message to chat {chat_id}: {e}", exc_info=True)

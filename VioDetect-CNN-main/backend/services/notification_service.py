"""
notification_service.py
=======================
Email / Telegram alerts (browser notifications are raised by the frontend itself).

Phase 7.5b (v3):
* message = label + confidence + mode + peak time in the video + filename + timestamp;
* the peak-segment snapshot (JPEG) is attached to the email and sent as a Telegram photo;
* cooldown of ``Config.ALERT_COOLDOWN_S`` (60 s) per source: a second alert from the same source within the
  cooldown is logged and not sent;
* secrets only from environment variables (``SMTP_USERNAME``, ``SMTP_PASSWORD``, ``SMTP_SERVER``,
  ``SMTP_PORT``, ``TELEGRAM_BOT_TOKEN``); the receiver address / chat id come from the settings table.

Transports are class attributes (``smtp_factory``, ``http_open``) so tests can swap in fake senders.
"""

import json
import smtplib
import threading
import time
import urllib.request
import uuid
from datetime import datetime
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from pathlib import Path
from typing import Any, Dict, Optional

from config import Config
from database.database import get_db_connection
from utils.logger import get_logger

logger = get_logger(__name__)


def fmt_time(seconds: Optional[float]) -> str:
    if seconds is None:
        return "?"
    s = int(round(float(seconds)))
    return f"{s // 3600}:{s % 3600 // 60:02d}:{s % 60:02d}" if s >= 3600 else f"{s // 60}:{s % 60:02d}"


def alert_text(a: Dict[str, Any]) -> Dict[str, str]:
    """Subject + body of one alert. ``a``: label, confidence, mode, peak {t_start, t_end}, filename, timestamp."""
    peak = a.get("peak") or {}
    peak_s = (f"{fmt_time(peak.get('t_start'))}–{fmt_time(peak.get('t_end'))}"
              if peak.get("t_start") is not None else "n/a")
    mode = {"fast": "fast (SigLIP2-B)", "accurate": "accurate (SigLIP2-so400m)"}.get(a.get("mode"), a.get("mode") or "legacy")
    if a.get("basis") == "binary":         # fast mode, and accurate "uncertain": p of the violent/crime flag
        thr = a.get("threshold")
        p = float(a["confidence"])
        if thr is None:
            conf_line = f"Flagged violent: p = {p:.2f}"
        elif p >= float(thr):
            conf_line = f"Flagged violent: p = {p:.2f} (threshold {float(thr):.2f})"
        else:                              # CRITICAL through a named crime class, flag itself below threshold
            conf_line = f"Violence flag: p = {p:.2f} (threshold {float(thr):.2f}, not reached)"
    else:
        conf_line = f"Confidence: {float(a['confidence']) * 100:.1f}%"
    lines = [f"Detected: {a['label']}",
             conf_line,
             f"Mode: {mode}",
             f"Peak in video: {peak_s}",
             f"File: {a['filename']}",
             f"Time: {a['timestamp']}"]
    subject = (f"VioDetect alert: {a['label']}" if a.get("basis") == "binary"
               else f"VioDetect alert: {a['label']} ({float(a['confidence']) * 100:.0f}%)")
    sim = "[SIMULATED] " if a.get("simulated") else ""    # Phase 9.2: simulated CCTV feed, never a real camera
    if sim:
        lines.insert(0, "Source: simulated CCTV feed (a stored test video), not a real camera")
    return {"subject": sim + subject,
            "body": sim + "VioDetect alert\n\n" + "\n".join(lines) + "\n",
            "caption": "🚨 " + sim + "VioDetect alert\n" + "\n".join(lines)}


class NotificationService:
    # transports (tests replace these with fakes)
    smtp_factory = smtplib.SMTP
    http_open = staticmethod(urllib.request.urlopen)

    _last_sent: Dict[str, float] = {}
    _cooldown_lock = threading.Lock()

    @classmethod
    def trigger_alerts(cls, filename: str, primary_prediction: str, detected_category: str, confidence_score: float,
                       respect_settings_threshold: bool = True, mode: Optional[str] = None,
                       peak: Optional[Dict[str, Any]] = None, snapshot_path: Optional[str] = None,
                       source: Optional[str] = None, basis: str = "class",
                       threshold: Optional[float] = None,
                       fallback: Optional[Dict[str, Any]] = None, simulated: bool = False) -> threading.Thread:
        """Dispatch in a background thread (returned, so callers/tests can join it)."""
        alert = {"filename": filename, "primary_prediction": primary_prediction, "label": detected_category,
                 "confidence": float(confidence_score), "mode": mode, "peak": peak, "snapshot_path": snapshot_path,
                 "source": source or filename, "basis": basis, "threshold": threshold, "fallback": fallback,
                 "simulated": bool(simulated)}
        thread = threading.Thread(target=cls._process_alerts, args=(alert, respect_settings_threshold), daemon=True)
        thread.start()
        return thread

    @classmethod
    def _cooldown_ok(cls, source: str) -> bool:
        """True (and the source's clock restarts) unless the source alerted within the cooldown."""
        now = time.monotonic()
        with cls._cooldown_lock:
            last = cls._last_sent.get(source)
            if last is not None and now - last < Config.ALERT_COOLDOWN_S:
                return False
            cls._last_sent[source] = now
            return True

    @classmethod
    def _process_alerts(cls, alert: Dict[str, Any], respect_settings_threshold: bool = True) -> Dict[str, Any]:
        """Returns what happened (for tests/logs): {"sent": [...], "skipped": reason}."""
        out: Dict[str, Any] = {"sent": [], "skipped": None}
        if alert["primary_prediction"] != "Violent":
            out["skipped"] = "not violent"
            return out
        try:
            with get_db_connection() as conn:
                settings = conn.execute("SELECT email_enabled, telegram_enabled, browser_enabled, confidence_threshold, "
                                        "email_receiver, telegram_chat_id FROM settings WHERE id = 1").fetchone()
            if not settings:
                out["skipped"] = "no settings row"
                return out
            if respect_settings_threshold and alert["confidence"] < float(settings["confidence_threshold"]):
                fb = alert.get("fallback")
                if not fb:
                    out["skipped"] = "below settings threshold"
                    logger.info(f"Alert skipped: confidence {alert['confidence']:.2f} < {settings['confidence_threshold']}")
                    return out
                # every CRITICAL video alerts (decision 2026-12-06): below the slider -> the generic label
                logger.info(f"{alert['label']} {alert['confidence']:.2f} < slider {settings['confidence_threshold']}; "
                            f"alerting as {fb['category']!r}")
                alert.update(label=fb["category"], confidence=float(fb["confidence"]), basis=fb.get("basis", "binary"),
                             threshold=fb.get("threshold"))
                out["fallback"] = True
            want_email = int(settings["email_enabled"]) == 1 and bool(settings["email_receiver"])
            want_tg = int(settings["telegram_enabled"]) == 1 and bool(settings["telegram_chat_id"])
            if not (want_email or want_tg):
                out["skipped"] = "no channel enabled"
                return out
            if not cls._cooldown_ok(alert["source"]):
                out["skipped"] = "cooldown"
                logger.info(f"Alert for source {alert['source']!r} suppressed (cooldown {Config.ALERT_COOLDOWN_S:.0f} s)")
                return out
            alert["timestamp"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            jpeg = None
            if alert.get("snapshot_path") and Path(alert["snapshot_path"]).exists():
                jpeg = Path(alert["snapshot_path"]).read_bytes()
            if want_email and cls._send_email(settings["email_receiver"], alert, jpeg):
                out["sent"].append("email")
            if want_tg and cls._send_telegram(settings["telegram_chat_id"], alert, jpeg):
                out["sent"].append("telegram")
        except Exception as e:  # noqa: BLE001 -- alerts must never break the analysis
            logger.error(f"Error processing notification alerts: {e}", exc_info=True)
            out["skipped"] = f"error: {e}"
        return out

    @classmethod
    def _send_email(cls, receiver: str, alert: Dict[str, Any], jpeg: Optional[bytes]) -> bool:
        if not Config.SMTP_USERNAME or not Config.SMTP_PASSWORD:
            logger.warning("SMTP credentials are not configured (env SMTP_USERNAME / SMTP_PASSWORD). Email skipped.")
            return False
        t = alert_text(alert)
        try:
            msg = MIMEMultipart()
            msg["From"] = Config.SMTP_USERNAME
            msg["To"] = receiver
            msg["Subject"] = t["subject"]
            msg.attach(MIMEText(t["body"], "plain", "utf-8"))
            if jpeg:
                img = MIMEImage(jpeg, _subtype="jpeg")
                img.add_header("Content-Disposition", "attachment", filename="peak_snapshot.jpg")
                msg.attach(img)
            server = cls.smtp_factory(Config.SMTP_SERVER, Config.SMTP_PORT, timeout=20)
            try:
                server.starttls()
                server.login(Config.SMTP_USERNAME, Config.SMTP_PASSWORD)
                server.sendmail(Config.SMTP_USERNAME, receiver, msg.as_string())
            finally:
                server.quit()
            logger.info(f"Alert email sent to {receiver}")
            return True
        except Exception as e:  # noqa: BLE001
            logger.error(f"Failed to send alert email to {receiver}: {e}", exc_info=True)
            return False

    @classmethod
    def _send_telegram(cls, chat_id: str, alert: Dict[str, Any], jpeg: Optional[bytes]) -> bool:
        if not Config.TELEGRAM_BOT_TOKEN:
            logger.warning("Telegram bot token is not configured (env TELEGRAM_BOT_TOKEN). Telegram skipped.")
            return False
        caption = alert_text(alert)["caption"]
        base = f"https://api.telegram.org/bot{Config.TELEGRAM_BOT_TOKEN}"
        try:
            if jpeg:
                boundary = uuid.uuid4().hex
                parts = []
                for name, value in (("chat_id", str(chat_id)), ("caption", caption)):
                    parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n"
                                 f"{value}\r\n".encode("utf-8"))
                parts.append(f"--{boundary}\r\nContent-Disposition: form-data; name=\"photo\"; "
                             f"filename=\"peak_snapshot.jpg\"\r\nContent-Type: image/jpeg\r\n\r\n".encode("utf-8")
                             + jpeg + b"\r\n")
                parts.append(f"--{boundary}--\r\n".encode("utf-8"))
                req = urllib.request.Request(f"{base}/sendPhoto", data=b"".join(parts), method="POST",
                                             headers={"Content-Type": f"multipart/form-data; boundary={boundary}"})
            else:
                req = urllib.request.Request(f"{base}/sendMessage", method="POST",
                                             data=json.dumps({"chat_id": chat_id, "text": caption}).encode("utf-8"),
                                             headers={"Content-Type": "application/json"})
            with cls.http_open(req, timeout=15) as response:
                res = json.loads(response.read().decode("utf-8"))
            if res.get("ok"):
                logger.info(f"Telegram alert sent to chat {chat_id}")
                return True
            logger.error(f"Telegram API error: {res.get('description')}")
            return False
        except Exception as e:  # noqa: BLE001 -- the token is part of the URL: never log the request itself
            logger.error(f"Failed to send Telegram alert to chat {chat_id}: {type(e).__name__}")
            return False

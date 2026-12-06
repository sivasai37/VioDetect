import sqlite3
from typing import Dict, Any, List
from database.database import get_db_connection
from utils.logger import get_logger

logger = get_logger(__name__)

class AnalyticsService:
    @staticmethod
    def get_dashboard_analytics() -> Dict[str, Any]:
        """
        Runs aggregated SQL queries on the detections database table 
        to compile analytics metrics for the dashboard.
        
        Returns:
            Dict[str, Any]: Compiled stats matching the dashboard schema.
        """
        # Baseline default structure
        stats = {
            "totalVideos": 0,
            "violentVideos": 0,
            "nonViolentVideos": 0,
            "averageConfidence": 0.0,
            "mostDetectedCategory": "N/A",
            "todayDetections": 0,
            "categoryDistribution": {},
            "dailyTrend": [],
            "recentDetections": []
        }

        try:
            with get_db_connection() as conn:
                cursor = conn.cursor()

                # 1. Total, Violent, Non-Violent, and Avg Confidence in one run
                summary_query = """
                SELECT 
                    COUNT(*) as total,
                    SUM(CASE WHEN primary_prediction = 'Violent' THEN 1 ELSE 0 END) as violent,
                    SUM(CASE WHEN primary_prediction = 'Non-Violent' THEN 1 ELSE 0 END) as non_violent,
                    AVG(confidence_score) as avg_conf
                FROM detections
                """
                cursor.execute(summary_query)
                summary_row = cursor.fetchone()
                
                if summary_row and summary_row['total'] > 0:
                    stats["totalVideos"] = summary_row['total']
                    stats["violentVideos"] = summary_row['violent'] or 0
                    stats["nonViolentVideos"] = summary_row['non_violent'] or 0
                    # Convert 0.0 - 1.0 confidence to 0.0 - 100.0 percentage range
                    stats["averageConfidence"] = round(float(summary_row['avg_conf'] or 0.0) * 100, 1)

                    # 2. Most Detected Category
                    cat_query = """
                    SELECT detected_category, COUNT(*) as count 
                    FROM detections 
                    GROUP BY detected_category 
                    ORDER BY count DESC 
                    LIMIT 1
                    """
                    cursor.execute(cat_query)
                    cat_row = cursor.fetchone()
                    if cat_row:
                        stats["mostDetectedCategory"] = cat_row['detected_category']

                    # 3. Today's detections (UTC comparison)
                    today_query = """
                    SELECT COUNT(*) as count 
                    FROM detections 
                    WHERE date(timestamp) = date('now')
                    """
                    cursor.execute(today_query)
                    today_row = cursor.fetchone()
                    if today_row:
                        stats["todayDetections"] = today_row['count']

                    # 4. Category Distribution dictionary
                    dist_query = """
                    SELECT detected_category, COUNT(*) as count 
                    FROM detections 
                    GROUP BY detected_category
                    """
                    cursor.execute(dist_query)
                    dist_rows = cursor.fetchall()
                    stats["categoryDistribution"] = {row['detected_category']: row['count'] for row in dist_rows}

                    # 5. Daily trend (Limited to last 30 days)
                    trend_query = """
                    SELECT date(timestamp) as date_day, COUNT(*) as count 
                    FROM detections 
                    GROUP BY date_day 
                    ORDER BY date_day ASC 
                    LIMIT 30
                    """
                    cursor.execute(trend_query)
                    trend_rows = cursor.fetchall()
                    stats["dailyTrend"] = [{"date": row['date_day'], "count": row['count']} for row in trend_rows]

                    # 6. Latest 5 detections for recent activity panel
                    recent_query = """
                    SELECT id, filename, primary_prediction, detected_category, confidence_score, timestamp 
                    FROM detections 
                    ORDER BY timestamp DESC 
                    LIMIT 5
                    """
                    cursor.execute(recent_query)
                    recent_rows = cursor.fetchall()
                    stats["recentDetections"] = [
                        {
                            "id": row['id'],
                            "filename": row['filename'],
                            "primary_prediction": row['primary_prediction'],
                            "detected_category": row['detected_category'],
                            "confidence_score": row['confidence_score'],
                            "timestamp": row['timestamp']
                        }
                        for row in recent_rows
                    ]

                    # 7. v3 (Phase 7): analyses per mode and per decision tier (old CNN rows: mode NULL)
                    cursor.execute("PRAGMA table_info(detections)")
                    if "mode" in {r[1] for r in cursor.fetchall()}:
                        cursor.execute("SELECT COALESCE(mode, 'legacy_cnn') AS m, COUNT(*) AS count "
                                       "FROM detections GROUP BY m")
                        stats["byMode"] = {r['m']: r['count'] for r in cursor.fetchall()}
                        cursor.execute("SELECT decision_tier, COUNT(*) AS count FROM detections "
                                       "WHERE decision_tier IS NOT NULL GROUP BY decision_tier")
                        stats["byDecisionTier"] = {r['decision_tier']: r['count'] for r in cursor.fetchall()}

        except sqlite3.Error as e:
            logger.error(f"SQLite error calculating dashboard stats: {e}", exc_info=True)
            # Re-raise to let routes handle properly
            raise e

        return stats

export interface PredictionResult {
  "Primary Prediction": string;
  "Detected Category": string;
  "Confidence Score": number;
}

export type LiveDetectionProps = {
  onPredictionChange?: (result: PredictionResult | null) => void;
};

export interface HistoryItem {
  id: number;
  filename: string;
  primary_prediction: string;
  detected_category: string;
  confidence_score: number;
  timestamp: string;
}

export interface AnalyticsData {
  totalVideos: number;
  violentVideos: number;
  nonViolentVideos: number;
  averageConfidence: number;
  mostDetectedCategory: string;
  todayDetections: number;
  categoryDistribution: Record<string, number>;
  dailyTrend: Array<{ date: string; count: number }>;
  recentDetections: HistoryItem[];
}

export interface NotificationSettings {
  email_enabled: boolean;
  telegram_enabled: boolean;
  browser_enabled: boolean;
  confidence_threshold: number;
  email_receiver: string;
  telegram_chat_id: string;
}

import { CONFIG } from "@/config/env";
import { PredictionResult, HistoryItem, AnalyticsData, NotificationSettings } from "@/types";

export const predictionApi = {
  /**
   * Uploads and runs violence analysis on a recorded video file.
   * 
   * @param file The video file to upload.
   * @returns A promise resolving to the prediction results.
   */
  async uploadVideo(file: File): Promise<PredictionResult> {
    const formData = new FormData();
    formData.append("file", file);

    const response = await fetch(`${CONFIG.API_BASE_URL}/predict`, {
      method: "POST",
      body: formData,
    });

    if (!response.ok) {
      throw new Error(`Video analysis request failed with status: ${response.status}`);
    }

    return response.json();
  },

  /**
   * Sends a single base64 webcam frame for real-time violence monitoring.
   * 
   * @param base64Image Base64 data URL string representing the video frame.
   * @returns A promise resolving to the single frame prediction results.
   */
  async analyzeFrame(base64Image: string): Promise<PredictionResult> {
    const response = await fetch(`${CONFIG.API_BASE_URL}/predict-frame`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify({ image: base64Image }),
    });

    if (!response.ok) {
      throw new Error(`Frame analysis request failed with status: ${response.status}`);
    }

    return response.json();
  },

  /**
   * Retrieves all predictions from database log history.
   */
  async getHistory(): Promise<HistoryItem[]> {
    const response = await fetch(`${CONFIG.API_BASE_URL}/history`);
    if (!response.ok) {
      throw new Error("Failed to load history list");
    }
    return response.json();
  },

  /**
   * Deletes a single detection record by its database ID.
   */
  async deleteHistoryItem(id: number): Promise<void> {
    const response = await fetch(`${CONFIG.API_BASE_URL}/history/${id}`, {
      method: "DELETE",
    });
    if (!response.ok) {
      throw new Error(`Failed to delete history record: ${id}`);
    }
  },

  /**
   * Clears all predictions from log history.
   */
  async clearHistory(): Promise<void> {
    const response = await fetch(`${CONFIG.API_BASE_URL}/history`, {
      method: "DELETE",
    });
    if (!response.ok) {
      throw new Error("Failed to clear history database");
    }
  },

  /**
   * Retrieves dashboard aggregated analytics from the backend.
   */
  async getAnalytics(): Promise<AnalyticsData> {
    const response = await fetch(`${CONFIG.API_BASE_URL}/analytics`);
    if (!response.ok) {
      throw new Error("Failed to load analytics metrics");
    }
    return response.json();
  },

  /**
   * Retrieves system notification parameters configuration.
   */
  async getSettings(): Promise<NotificationSettings> {
    const response = await fetch(`${CONFIG.API_BASE_URL}/settings`);
    if (!response.ok) {
      throw new Error("Failed to load notification settings");
    }
    return response.json();
  },

  /**
   * Updates notification parameter settings in the backend.
   */
  async updateSettings(settings: NotificationSettings): Promise<void> {
    const response = await fetch(`${CONFIG.API_BASE_URL}/settings`, {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
      },
      body: JSON.stringify(settings),
    });
    if (!response.ok) {
      throw new Error("Failed to update notification settings");
    }
  },
};

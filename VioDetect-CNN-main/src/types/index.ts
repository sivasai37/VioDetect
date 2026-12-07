/** Alert settings as GET/PUT /settings serve them (Alert Configuration page). */
export interface NotificationSettings {
  email_enabled: boolean;
  telegram_enabled: boolean;
  browser_enabled: boolean;
  confidence_threshold: number;
  email_receiver: string;
  telegram_chat_id: string;
}

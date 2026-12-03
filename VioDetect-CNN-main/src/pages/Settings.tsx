import React, { useState, useEffect } from "react";
import {
  Bell,
  Mail,
  Send,
  Sliders,
  Save,
  Loader2,
  ShieldCheck,
  ShieldAlert,
  Moon,
  Sun,
  Laptop,
  CheckCircle2,
  Info
} from "lucide-react";
import { DashboardLayout } from "@/components/layout/DashboardLayout";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import { Switch } from "@/components/ui/switch";
import { Slider } from "@/components/ui/slider";
import { useToast } from "@/hooks/use-toast";
import { useNotification } from "@/hooks/useNotification";
import { useTheme } from "@/context/ThemeContext";
import { predictionApi } from "@/api/predictionApi";
import { NotificationSettings } from "@/types";
import { cn } from "@/lib/utils";

export default function SettingsPage() {
  const [settings, setSettings] = useState<NotificationSettings>({
    email_enabled: false,
    telegram_enabled: false,
    browser_enabled: false,
    confidence_threshold: 0.60,
    email_receiver: "",
    telegram_chat_id: "",
  });

  const [isLoading, setIsLoading] = useState(true);
  const [isSaving, setIsSaving] = useState(false);
  const { toast } = useToast();
  const { permission, requestPermission } = useNotification();
  const { theme, setTheme } = useTheme();

  useEffect(() => {
    async function load() {
      try {
        const fetched = await predictionApi.getSettings();
        setSettings(fetched);
        localStorage.setItem("viodetect_settings", JSON.stringify(fetched));
      } catch (err) {
        console.error("Failed to load settings from server:", err);
        const local = localStorage.getItem("viodetect_settings");
        if (local) {
          try {
            setSettings(JSON.parse(local));
          } catch {}
        }
      } finally {
        setIsLoading(false);
      }
    }
    void load();
  }, []);

  const handleSave = async (e: React.FormEvent) => {
    e.preventDefault();
    setIsSaving(true);
    try {
      if (settings.email_enabled && !settings.email_receiver.trim()) {
        throw new Error("Recipient email address is required when email alerts are enabled.");
      }
      if (settings.telegram_enabled && !settings.telegram_chat_id.trim()) {
        throw new Error("Telegram Chat ID is required when Telegram alerts are enabled.");
      }

      await predictionApi.updateSettings(settings);
      localStorage.setItem("viodetect_settings", JSON.stringify(settings));

      toast({
        title: "Settings Saved",
        description: "Your notification parameters and alert thresholds were updated successfully.",
      });
    } catch (err: any) {
      toast({
        title: "Failed to Update Settings",
        description: err.message || "An unexpected error occurred while saving.",
        variant: "destructive",
      });
    } finally {
      setIsSaving(false);
    }
  };

  return (
    <DashboardLayout
      title="Alert Thresholds & Platform Settings"
      description="Configure automated alert triggers, multi-channel notifications, and interface theme preferences."
    >
      <div className="max-w-4xl mx-auto space-y-6">
        {isLoading ? (
          <div className="flex flex-col items-center justify-center p-20 text-muted-foreground">
            <Loader2 className="h-8 w-8 animate-spin text-primary mb-3" />
            <p className="text-xs font-semibold">Loading system settings...</p>
          </div>
        ) : (
          <form onSubmit={handleSave} className="space-y-6">
            {/* Theme Preference Card */}
            <div className="p-5 md:p-6 rounded-2xl border border-border bg-card shadow-sm">
              <div className="flex items-center gap-2.5 mb-4">
                <div className="h-8 w-8 rounded-lg bg-primary/10 border border-primary/20 flex items-center justify-center text-primary">
                  {theme === "dark" ? <Moon className="h-4 w-4" /> : <Sun className="h-4 w-4" />}
                </div>
                <div>
                  <h3 className="text-sm font-bold text-foreground">
                    Display Appearance & Theme
                  </h3>
                  <p className="text-[11px] text-muted-foreground">
                    Choose between high-contrast light mode or dark obsidian surveillance mode
                  </p>
                </div>
              </div>

              <div className="grid grid-cols-2 gap-3 max-w-md">
                <div
                  onClick={() => setTheme("dark")}
                  className={cn(
                    "p-3.5 rounded-xl border-2 cursor-pointer transition-all flex items-center gap-3",
                    theme === "dark"
                      ? "border-primary bg-primary/5 text-foreground font-semibold"
                      : "border-border hover:border-border/80 text-muted-foreground"
                  )}
                >
                  <div className="h-8 w-8 rounded-lg bg-slate-900 border border-slate-800 flex items-center justify-center text-sky-400">
                    <Moon className="h-4 w-4" />
                  </div>
                  <div>
                    <div className="text-xs font-bold text-foreground">Dark Mode</div>
                    <div className="text-[10px] text-muted-foreground">Obsidian Surveillance</div>
                  </div>
                </div>

                <div
                  onClick={() => setTheme("light")}
                  className={cn(
                    "p-3.5 rounded-xl border-2 cursor-pointer transition-all flex items-center gap-3",
                    theme === "light"
                      ? "border-primary bg-primary/5 text-foreground font-semibold"
                      : "border-border hover:border-border/80 text-muted-foreground"
                  )}
                >
                  <div className="h-8 w-8 rounded-lg bg-slate-100 border border-slate-200 flex items-center justify-center text-amber-500">
                    <Sun className="h-4 w-4" />
                  </div>
                  <div>
                    <div className="text-xs font-bold text-foreground">Light Mode</div>
                    <div className="text-[10px] text-muted-foreground">Clean Crisp Slate</div>
                  </div>
                </div>
              </div>
            </div>

            {/* Confidence Threshold Card */}
            <div className="p-5 md:p-6 rounded-2xl border border-border bg-card shadow-sm">
              <div className="flex items-center gap-2.5 mb-4">
                <div className="h-8 w-8 rounded-lg bg-primary/10 border border-primary/20 flex items-center justify-center text-primary">
                  <Sliders className="h-4 w-4" />
                </div>
                <div>
                  <h3 className="text-sm font-bold text-foreground">
                    Threat Alert Confidence Threshold
                  </h3>
                  <p className="text-[11px] text-muted-foreground">
                    Minimum model certainty required before firing automated alert notifications
                  </p>
                </div>
              </div>

              <div className="space-y-4 max-w-xl">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-medium text-muted-foreground">
                    Trigger Threshold:
                  </span>
                  <span className="font-mono text-sm font-bold text-primary px-2.5 py-0.5 rounded-md bg-primary/10 border border-primary/20">
                    {Math.round(settings.confidence_threshold * 100)}%
                  </span>
                </div>

                <Slider
                  min={0.3}
                  max={0.95}
                  step={0.05}
                  value={[settings.confidence_threshold]}
                  onValueChange={([val]) =>
                    setSettings({ ...settings, confidence_threshold: val })
                  }
                  className="py-2"
                />

                <div className="flex justify-between text-[10px] text-muted-foreground">
                  <span>30% (High Sensitivity)</span>
                  <span>60% (Default Recommended)</span>
                  <span>95% (Strict Certainty)</span>
                </div>
              </div>
            </div>

            {/* Notification Channels Card */}
            <div className="p-5 md:p-6 rounded-2xl border border-border bg-card shadow-sm space-y-5">
              <div className="flex items-center gap-2.5 mb-2">
                <div className="h-8 w-8 rounded-lg bg-primary/10 border border-primary/20 flex items-center justify-center text-primary">
                  <Bell className="h-4 w-4" />
                </div>
                <div>
                  <h3 className="text-sm font-bold text-foreground">
                    Notification Dispatch Channels
                  </h3>
                  <p className="text-[11px] text-muted-foreground">
                    Configure destinations for real-time violence alerts
                  </p>
                </div>
              </div>

              {/* Safety notice banner */}
              <div className="flex items-start gap-2.5 p-3 rounded-xl border border-sky-500/20 bg-sky-500/5 text-sky-800 dark:text-sky-300 text-xs">
                <Info className="h-4 w-4 text-sky-500 shrink-0 mt-0.5" />
                <div>
                  <span className="font-semibold block">Notification Safety Active</span>
                  <span className="text-[11px] opacity-90">
                    Outbound SMTP and Telegram calls are sandboxed when environment variables are unset. Alert triggers are safely verified via backend logs.
                  </span>
                </div>
              </div>

              {/* Channel 1: Email */}
              <div className="pt-3 border-t border-border space-y-3">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2.5">
                    <Mail className="h-4 w-4 text-muted-foreground" />
                    <div>
                      <div className="text-xs font-bold text-foreground">Email Notifications</div>
                      <div className="text-[11px] text-muted-foreground">Send incident report to security officer</div>
                    </div>
                  </div>
                  <Switch
                    checked={settings.email_enabled}
                    onCheckedChange={(checked) =>
                      setSettings({ ...settings, email_enabled: checked })
                    }
                  />
                </div>

                {settings.email_enabled && (
                  <div className="pl-6 pt-1 max-w-md">
                    <label className="text-[11px] font-medium text-muted-foreground block mb-1">
                      Recipient Email Address
                    </label>
                    <Input
                      type="email"
                      value={settings.email_receiver}
                      onChange={(e) =>
                        setSettings({ ...settings, email_receiver: e.target.value })
                      }
                      placeholder="security-desk@institution.edu"
                      className="h-9 text-xs rounded-xl bg-muted/40"
                    />
                  </div>
                )}
              </div>

              {/* Channel 2: Telegram */}
              <div className="pt-3 border-t border-border space-y-3">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2.5">
                    <Send className="h-4 w-4 text-muted-foreground" />
                    <div>
                      <div className="text-xs font-bold text-foreground">Telegram Alerts</div>
                      <div className="text-[11px] text-muted-foreground">Push notifications to mobile Telegram group</div>
                    </div>
                  </div>
                  <Switch
                    checked={settings.telegram_enabled}
                    onCheckedChange={(checked) =>
                      setSettings({ ...settings, telegram_enabled: checked })
                    }
                  />
                </div>

                {settings.telegram_enabled && (
                  <div className="pl-6 pt-1 max-w-md">
                    <label className="text-[11px] font-medium text-muted-foreground block mb-1">
                      Telegram Chat ID / Channel ID
                    </label>
                    <Input
                      type="text"
                      value={settings.telegram_chat_id}
                      onChange={(e) =>
                        setSettings({ ...settings, telegram_chat_id: e.target.value })
                      }
                      placeholder="@surveillance_channel or -10012345678"
                      className="h-9 text-xs rounded-xl bg-muted/40"
                    />
                  </div>
                )}
              </div>

              {/* Channel 3: Browser Notifications */}
              <div className="pt-3 border-t border-border space-y-3">
                <div className="flex items-center justify-between">
                  <div className="flex items-center gap-2.5">
                    <Bell className="h-4 w-4 text-muted-foreground" />
                    <div>
                      <div className="text-xs font-bold text-foreground">Browser Push Notifications</div>
                      <div className="text-[11px] text-muted-foreground">In-browser desktop alerts during live monitoring</div>
                    </div>
                  </div>
                  <Switch
                    checked={settings.browser_enabled}
                    onCheckedChange={(checked) =>
                      setSettings({ ...settings, browser_enabled: checked })
                    }
                  />
                </div>

                {settings.browser_enabled && permission !== "granted" && (
                  <div className="pl-6 pt-1">
                    <Button
                      type="button"
                      variant="outline"
                      size="sm"
                      onClick={requestPermission}
                      className="text-xs h-8 rounded-xl border-primary/30 text-primary hover:bg-primary/10"
                    >
                      Request Browser Permission ({permission})
                    </Button>
                  </div>
                )}
              </div>
            </div>

            {/* Submit Button */}
            <div className="flex justify-end pt-2">
              <Button
                type="submit"
                disabled={isSaving}
                className="rounded-xl px-6 py-2.5 font-semibold text-xs shadow-md gap-2"
              >
                {isSaving ? (
                  <>
                    <Loader2 className="h-4 w-4 animate-spin" />
                    <span>Saving Changes...</span>
                  </>
                ) : (
                  <>
                    <Save className="h-4 w-4" />
                    <span>Save Configuration</span>
                  </>
                )}
              </Button>
            </div>
          </form>
        )}
      </div>
    </DashboardLayout>
  );
}

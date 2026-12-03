import { useState, useEffect, useCallback } from "react";
import { useToast } from "@/hooks/use-toast";

export function useNotification() {
  const [permission, setPermission] = useState<NotificationPermission | "unsupported">("default");
  const { toast } = useToast();

  useEffect(() => {
    if (!("Notification" in window)) {
      setPermission("unsupported");
    } else {
      setPermission(Notification.permission);
    }
  }, []);

  const requestPermission = useCallback(async () => {
    if (!("Notification" in window)) {
      toast({
        title: "Unsupported",
        description: "Browser notifications are not supported in this browser.",
        variant: "destructive",
      });
      return "unsupported";
    }

    try {
      const result = await Notification.requestPermission();
      setPermission(result);
      if (result === "granted") {
        toast({
          title: "Permission Granted",
          description: "You will now receive desktop alerts for safety threats.",
        });
      } else if (result === "denied") {
        toast({
          title: "Permission Denied",
          description: "Desktop alerts are blocked. Enable them in your browser settings.",
          variant: "destructive",
        });
      }
      return result;
    } catch (err) {
      console.error("Failed to request notification permission:", err);
      return "default";
    }
  }, [toast]);

  const triggerBrowserAlert = useCallback((title: string, body: string) => {
    if (!("Notification" in window) || Notification.permission !== "granted") {
      return;
    }

    try {
      new Notification(title, {
        body,
        icon: "/placeholder.svg", // Fallback icon path
      });
    } catch (err) {
      console.error("Failed to trigger browser alert:", err);
    }
  }, []);

  return {
    permission,
    requestPermission,
    triggerBrowserAlert,
  };
}

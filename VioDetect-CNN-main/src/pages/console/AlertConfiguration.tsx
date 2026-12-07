import { useEffect, useState } from "react";
import { useQuery, useQueryClient } from "@tanstack/react-query";
import { toast } from "sonner";
import { PageTitle } from "@/components/console/ConsoleLayout";
import { consoleApi } from "@/api/consoleApi";
import { useSystemStatus } from "@/hooks/useConsole";
import { alertRules } from "@/lib/alertRules";
import type { NotificationSettings } from "@/types";
import type { ChannelStatus } from "@/types/console";

const yes = (b: boolean | undefined) =>
  b ? <span className="text-cc-green">yes</span> : <span className="text-cc-amber">no</span>;
const td = "px-3.5 py-3";
const th = "px-3.5 py-2.5 border-b border-cc-line font-normal";
const field =
  "min-h-[40px] bg-cc-nav text-cc-hi border border-cc-line2 rounded-md px-2.5 focus-visible:outline focus-visible:outline-2 focus-visible:outline-cc-accent";

function willSend(c: ChannelStatus | undefined, serverOn: boolean) {
  if (!c) return <span className="text-cc-dim">—</span>;
  if (c.will_send) return <span className="text-cc-green font-bold">YES</span>;
  const why = !serverOn
    ? "paused on server (VIODETECT_ALERTS=0)"
    : !c.enabled
      ? "channel off"
      : !c.destination_set
        ? "no destination"
        : `set ${c.missing_env.join(" / ")}`;
  return <span className="text-cc-amber font-bold">NO · {why}</span>;
}

function permissionText(): string {
  if (typeof Notification === "undefined") return "not supported by this browser";
  return { granted: "allowed in this browser", denied: "blocked in this browser", default: "not asked yet" }[
    Notification.permission
  ];
}

export function AlertConfiguration() {
  const { data: status } = useSystemStatus();
  const qc = useQueryClient();
  const { data: saved, isError } = useQuery({ queryKey: ["settings"], queryFn: consoleApi.settings });
  const [form, setForm] = useState<NotificationSettings | null>(null);
  const [busy, setBusy] = useState(false);
  const [perm, setPerm] = useState(permissionText());

  useEffect(() => {
    if (saved && !form) setForm(saved);
  }, [saved, form]);

  const ch = status?.alerts.channels;
  const serverOn = status?.alerts.server_alerts_enabled ?? true;
  const dirty = !!form && !!saved && JSON.stringify(form) !== JSON.stringify(saved);
  const set = (patch: Partial<NotificationSettings>) => setForm((f) => (f ? { ...f, ...patch } : f));

  const save = async () => {
    if (!form) return;
    setBusy(true);
    try {
      await consoleApi.saveSettings(form);
      await Promise.all([
        qc.invalidateQueries({ queryKey: ["settings"] }),
        qc.invalidateQueries({ queryKey: ["v3-status"] }),
      ]);
      setForm(null); // reload from the server
      toast.success("Alert configuration saved.");
    } catch (e) {
      toast.error(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const askPermission = async () => {
    if (typeof Notification === "undefined") return;
    await Notification.requestPermission();
    setPerm(permissionText());
  };

  const toggle = (key: "telegram_enabled" | "email_enabled" | "browser_enabled", label: string) => (
    <label className="inline-flex items-center gap-2 min-h-[32px] cursor-pointer">
      <input
        type="checkbox"
        checked={!!form?.[key]}
        disabled={!form}
        onChange={(e) => set({ [key]: e.target.checked } as Partial<NotificationSettings>)}
        className="w-4 h-4 accent-cc-accent"
        aria-label={`${label} enabled`}
      />
      {form?.[key] ? "on" : "off"}
    </label>
  );

  return (
    <div className="flex flex-col gap-3.5 max-w-[1080px]">
      <PageTitle>Alert Configuration</PageTitle>
      {isError && <p role="alert" className="m-0 text-cc-red">Could not load the settings from the backend.</p>}
      {status && !serverOn && (
        <p className="m-0 text-cc-amber" role="status">
          Alerts are paused on the server (VIODETECT_ALERTS=0). Nothing is sent until the backend runs without it.
        </p>
      )}

      <section aria-label="Channels" className="bg-cc-panel border border-cc-line rounded-lg overflow-x-auto">
        <table className="w-full border-collapse min-w-[720px]">
          <caption className="sr-only">Alert channels: yes/no status only; no secrets are shown.</caption>
          <thead>
            <tr className="font-mono text-[11px] text-cc-dim text-left">
              <th scope="col" className={th}>CHANNEL</th>
              <th scope="col" className={th}>ENABLED</th>
              <th scope="col" className={th}>DESTINATION SET</th>
              <th scope="col" className={th}>CREDENTIALS (SERVER ENV)</th>
              <th scope="col" className={th}>WILL SEND</th>
            </tr>
          </thead>
          <tbody className="font-mono">
            <tr className="border-b border-cc-row" data-testid="row-telegram">
              <th scope="row" className={`${td} text-left font-sans font-normal text-cc-hi`}>Telegram</th>
              <td className={td}>{toggle("telegram_enabled", "Telegram")}</td>
              <td className={td}>{yes(ch?.telegram.destination_set)}</td>
              <td className={td}>{yes(ch?.telegram.credentials_set)}</td>
              <td className={td}>{willSend(ch?.telegram, serverOn)}</td>
            </tr>
            <tr className="border-b border-cc-row" data-testid="row-email">
              <th scope="row" className={`${td} text-left font-sans font-normal text-cc-hi`}>Email</th>
              <td className={td}>{toggle("email_enabled", "Email")}</td>
              <td className={td}>{yes(ch?.email.destination_set)}</td>
              <td className={td}>{yes(ch?.email.credentials_set)}</td>
              <td className={td}>{willSend(ch?.email, serverOn)}</td>
            </tr>
            <tr data-testid="row-browser">
              <th scope="row" className={`${td} text-left font-sans font-normal text-cc-hi`}>Browser notification</th>
              <td className={td}>{toggle("browser_enabled", "Browser notification")}</td>
              <td className={`${td} text-cc-dim`}>this browser</td>
              <td className={`${td} text-cc-dim`}>
                {perm}
                {perm === "not asked yet" && (
                  <button type="button" onClick={askPermission} className="ml-2 text-cc-accent underline bg-transparent border-0">
                    allow
                  </button>
                )}
              </td>
              <td className={`${td} text-cc-soft`}>while a console page is open</td>
            </tr>
          </tbody>
        </table>
      </section>

      <div className="flex flex-wrap gap-3.5">
        <section aria-labelledby="dest-h" className="flex-[1_1_360px] bg-cc-panel border border-cc-line rounded-lg p-3.5 flex flex-col gap-3">
          <h2 id="dest-h" className="font-mono m-0 text-xs text-cc-dim tracking-[0.06em]">DESTINATIONS</h2>
          <label className="flex flex-col gap-1 text-xs text-cc-dim">
            Email receiver
            <input
              type="email"
              className={field}
              value={form?.email_receiver ?? ""}
              disabled={!form}
              onChange={(e) => set({ email_receiver: e.target.value })}
            />
          </label>
          <label className="flex flex-col gap-1 text-xs text-cc-dim">
            Telegram chat id
            <input
              type="text"
              inputMode="numeric"
              className={field}
              value={form?.telegram_chat_id ?? ""}
              disabled={!form}
              onChange={(e) => set({ telegram_chat_id: e.target.value })}
            />
          </label>
          <p className="m-0 text-[11px] text-cc-faint">
            Tokens and passwords are never shown or stored here; they live only in the server's environment.
          </p>
        </section>

        <section aria-labelledby="thr-h" className="flex-[1_1_360px] bg-cc-panel border border-cc-line rounded-lg p-3.5 flex flex-col gap-3">
          <h2 id="thr-h" className="font-mono m-0 text-xs text-cc-dim tracking-[0.06em]">THRESHOLD AND COOLDOWN</h2>
          <label className="flex flex-col gap-1.5 text-xs text-cc-dim">
            <span>
              Accurate-mode class / group confidence threshold{" "}
              <span className="font-mono text-base text-cc-hi" data-testid="slider-value">
                {form ? `${Math.round(form.confidence_threshold * 100)}%` : "—"}
              </span>
            </span>
            <input
              type="range"
              min={30}
              max={95}
              step={1}
              disabled={!form}
              value={form ? Math.round(form.confidence_threshold * 100) : 60}
              onChange={(e) => set({ confidence_threshold: Number(e.target.value) / 100 })}
              className="w-full accent-cc-accent"
              aria-label="Accurate-mode confidence threshold"
            />
            <span className="text-[11px] text-cc-faint">
              Below it, a CRITICAL accurate result still alerts, as "Suspicious activity (most likely …)".
            </span>
          </label>
          <div className="text-xs text-cc-dim">
            Cooldown per source{" "}
            <span className="font-mono text-cc-hi">{status ? `${Math.round(status.alerts.cooldown_s)} s` : "—"}</span>{" "}
            <span className="text-cc-faint">(server setting VIODETECT_ALERT_COOLDOWN_S)</span>
          </div>
          <button
            type="button"
            onClick={save}
            disabled={!dirty || busy}
            className="self-start min-h-[44px] px-[18px] rounded-md border-0 bg-cc-button text-white font-semibold disabled:opacity-50 disabled:cursor-not-allowed"
          >
            {busy ? "Saving…" : dirty ? "Save configuration" : "Saved"}
          </button>
        </section>
      </div>

      <section aria-labelledby="rules-h" className="bg-cc-panel border border-cc-line rounded-lg px-4 py-3.5">
        <h2 id="rules-h" className="font-mono m-0 mb-2.5 text-xs text-cc-dim tracking-[0.06em]">WHEN AN ALERT IS SENT</h2>
        <ul className="m-0 pl-[18px] flex flex-col gap-2 leading-normal list-disc" data-testid="rules">
          {alertRules(status).map((r) => (
            <li key={r.title}>
              <strong className="text-cc-hi">{r.title}</strong> {r.text}
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}

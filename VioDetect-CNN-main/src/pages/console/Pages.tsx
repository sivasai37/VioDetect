import { Link } from "react-router-dom";
import { PageTitle } from "@/components/console/ConsoleLayout";

/** Placeholder until the live section (planned after 8.5). Same content as the approved mockup. */
export function LiveCamera() {
  return (
    <div className="flex flex-col gap-3.5 max-w-[1080px]">
      <PageTitle>Live Camera</PageTitle>
      <div className="relative aspect-video max-h-[480px] bg-cc-well border border-cc-line2 rounded-lg flex flex-col items-center justify-center gap-2.5 text-center p-5">
        <div className="font-mono absolute top-3 left-3.5 text-xs text-[#5C6E7E]">CAM —</div>
        <div className="font-mono absolute top-3 right-3.5 text-xs text-[#5C6E7E]">○ NOT RECORDING</div>
        <div className="font-mono text-sm tracking-[0.2em] text-cc-amber">LIVE MODE IS BEING UPGRADED</div>
        <p className="max-w-[520px] text-cc-soft leading-relaxed m-0">
          The v3 models analyse video clips, not single frames. Live analysis returns with a rolling buffer. Until then,
          record a clip and use{" "}
          <Link to="/analyze" className="text-cc-accent hover:text-[#B5E1FA]">
            Analyze Footage
          </Link>
          .
        </p>
        <button
          disabled
          className="min-h-[44px] px-[18px] rounded-md border border-cc-line2 bg-cc-panel text-cc-faint cursor-not-allowed"
        >
          Start camera (unavailable)
        </button>
      </div>
      <section aria-labelledby="live-planned" className="bg-cc-panel border border-cc-line rounded-lg px-4 py-3.5">
        <h2 id="live-planned" className="font-mono m-0 mb-2.5 text-xs text-cc-dim tracking-[0.06em]">
          PLANNED · AFTER 8.5
        </h2>
        <ul className="m-0 pl-[18px] flex flex-col gap-2 leading-normal list-disc">
          <li>
            <strong className="text-cc-hi">Webcam, rolling buffer:</strong> keep the last ~16 s, run fast mode about every 5
            s, flag the tile and alert on detection.
          </li>
          <li>
            <strong className="text-cc-hi">Simulated CCTV feed:</strong> play a chosen video as a camera tile labelled
            SIMULATED FEED with a REC overlay, analyse it as it plays, flash the tile red and send the Telegram alert on
            detection.
          </li>
          <li>Latency will be measured on this machine's GPU before it is shown here.</li>
        </ul>
      </section>
    </div>
  );
}

export function ConsoleNotFound() {
  return (
    <>
      <PageTitle>Page not found</PageTitle>
      <p className="text-cc-soft m-0">
        No console page at this address. <Link to="/" className="text-cc-accent">Back to the Monitoring Wall</Link>.
      </p>
    </>
  );
}

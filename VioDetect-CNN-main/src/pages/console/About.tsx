import { Link } from "react-router-dom";
import { PageTitle } from "@/components/console/ConsoleLayout";

// Phase 8.5: the landing page, rewritten with measured numbers only. Every figure below is copied from
// docs/v3_phase7_backend.md (7.2 times, 7.3 thresholds and Anomaly_Test) and docs/v3_phase5_results.md
// (calibrated answers on Anomaly_Test). Nothing is estimated here.

export const CRIME_CLASSES = [
  "Abuse", "Arrest", "Arson", "Assault", "Burglary", "Explosion", "Fighting",
  "RoadAccidents", "Robbery", "Shooting", "Shoplifting", "Stealing", "Vandalism",
] as const;

type Row = { label: string; fast: string; accurate: string };

export const MEASURED: Row[] = [
  { label: "Vision model", fast: "SigLIP2-B, 224 px", accurate: "SigLIP2-so400m, 384 px" },
  { label: "Frames encoded per video", fast: "64 (16 segments × 4)", accurate: "32 (8 segments × 4)" },
  { label: "Time per video on this laptop (MX450), median (min–max) of 20", fast: "12.9 s (10.4–18.8)", accurate: "94.2 s (67.8–95.8)" },
  { label: "Model load, once", fast: "10.9 s", accurate: "30.5 s" },
  { label: "Flag threshold (chosen on validation for 95% recall)", fast: "0.707", accurate: "0.753" },
  { label: "Anomaly_Test AUC (290 videos)", fast: "0.966", accurate: "0.985" },
  { label: "Anomaly_Test crimes flagged (recall)", fast: "92.1% (129 / 140)", accurate: "93.6% (131 / 140)" },
  { label: "Anomaly_Test normal videos flagged (false alarms)", fast: "10.0% (15 / 150)", accurate: "6.7% (10 / 150)" },
  {
    label: "Class answer on Anomaly_Test",
    fast: "No class claim. The top-3 contains the true class for 82% of videos.",
    accurate: "A class for 40% of videos (93% correct), a group for 10%, “uncertain” + top-3 for 49%; confidently wrong 4%.",
  },
];

const card = "bg-cc-panel border border-cc-line rounded-lg px-4 py-3.5";
const h2 = "font-mono m-0 mb-2.5 text-xs text-cc-dim tracking-[0.06em]";

export function About() {
  return (
    <div className="flex flex-col gap-3.5 max-w-[1080px]">
      <PageTitle aside="MEASURED NUMBERS ONLY">About VioDetect</PageTitle>

      <section aria-labelledby="about-what" className={card}>
        <h2 id="about-what" className={h2}>
          WHAT IT DOES
        </h2>
        <p className="m-0 leading-relaxed max-w-[760px]">
          VioDetect checks recorded CCTV clips for crime and violence. Upload a clip on{" "}
          <Link to="/analyze" className="text-cc-accent">
            Analyze Footage
          </Link>
          . The console shows whether it is flagged, the most likely classes, a timeline of where in the clip the model
          reacts most, and a snapshot of that moment. Flagged clips appear on the Monitoring Wall and can send a Telegram,
          e-mail or browser alert. Everything runs on this laptop.
        </p>
      </section>

      <section aria-labelledby="about-how" className={card}>
        <h2 id="about-how" className={h2}>
          HOW IT WORKS
        </h2>
        <ol className="m-0 pl-5 flex flex-col gap-1.5 leading-relaxed list-decimal">
          <li>The clip is split into equal segments, and 4 frames are taken from each segment.</li>
          <li>A SigLIP2 vision model turns each frame into a feature vector, on the GPU in half precision.</li>
          <li>
            Four small heads trained on UCF-Crime score the segments. Their average gives a probability that the clip
            shows one of the 13 crime classes, the top-3 classes, and a relative score for each segment (the timeline).
          </li>
          <li>
            The clip is <strong className="text-cc-hi">flagged</strong> when that probability reaches the mode's
            threshold. Accurate mode also gives a calibrated answer: a class, a group (Theft, Violence, Fire), or
            “uncertain” with the top-3 when it is not sure.
          </li>
        </ol>
      </section>

      <section aria-labelledby="about-measured" className={card}>
        <h2 id="about-measured" className={h2}>
          FAST AND ACCURATE MODE · MEASURED
        </h2>
        <div className="overflow-x-auto">
          <table className="w-full border-collapse text-[13px]">
            <caption className="sr-only">Measured numbers for fast and accurate mode</caption>
            <thead>
              <tr className="text-left text-cc-dim">
                <th scope="col" className="font-normal py-1.5 pr-4 border-b border-cc-line2">
                  &nbsp;
                </th>
                <th scope="col" className="font-mono font-normal py-1.5 pr-4 border-b border-cc-line2">
                  FAST
                </th>
                <th scope="col" className="font-mono font-normal py-1.5 border-b border-cc-line2">
                  ACCURATE
                </th>
              </tr>
            </thead>
            <tbody>
              {MEASURED.map((r) => (
                <tr key={r.label} className="align-top">
                  <th scope="row" className="text-left font-normal text-cc-soft py-1.5 pr-4 border-b border-cc-line">
                    {r.label}
                  </th>
                  <td className="text-cc-hi py-1.5 pr-4 border-b border-cc-line">{r.fast}</td>
                  <td className="text-cc-hi py-1.5 border-b border-cc-line">{r.accurate}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="m-0 mt-2.5 text-xs text-cc-dim leading-relaxed">
          Anomaly_Test is UCF-Crime's held-out test set: 140 crime and 150 normal videos, scored once after every
          choice had been made on validation. Each mode is an ensemble of 4 heads trained on the other 1,102 labelled
          videos (1,450 in the dataset).
        </p>
      </section>

      <section aria-labelledby="about-limits" className={card}>
        <h2 id="about-limits" className={h2}>
          LIMITS · READ BEFORE TRUSTING AN ALERT
        </h2>
        <ul className="m-0 pl-5 flex flex-col gap-1.5 leading-relaxed list-disc">
          <li>
            About <strong className="text-cc-hi">1 in 10</strong> normal test videos is flagged in fast mode, and about
            1 in 15 in accurate mode. Real CCTV is mostly normal, so most alerts there will be false alarms.
          </li>
          <li>
            The models learned from UCF-Crime only (low-resolution CCTV). Other footage, such as phone or internet
            videos, can be flagged wrongly: a singing video was flagged in both modes during testing.
          </li>
          <li>
            Some classes are weak. Shooting clips are flagged (21 of 23 in fast mode, 22 of 23 in accurate mode on
            Anomaly_Test), but accurate mode never named the class Shooting for them. Fighting and Assault were never
            named either (0 of 8). For 4 of those 8 it answered the Violence group instead.
          </li>
          <li>The thresholds were chosen on validation data and were not tuned on test or demo videos.</li>
          <li>The timeline score is relative within one video. It is not a probability.</li>
        </ul>
      </section>

      <section aria-labelledby="about-classes" className={card}>
        <h2 id="about-classes" className={h2}>
          THE 13 CRIME CLASSES (UCF-CRIME)
        </h2>
        <ul className="m-0 p-0 list-none flex flex-wrap gap-2" aria-label="Crime classes">
          {CRIME_CLASSES.map((c) => (
            <li key={c} className="font-mono text-xs border border-cc-line2 rounded-[3px] px-2 py-1 text-cc-soft">
              {c}
            </li>
          ))}
        </ul>
      </section>
    </div>
  );
}

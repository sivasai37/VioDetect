import os
import sys
import json
import argparse
from pathlib import Path
import numpy as np

# Add backend directory to sys.path
BASE_BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_BACKEND))

from utils.constants import CLASS_NAMES
from services.model_service import ModelService
from services.video_service import VideoService

def evaluate_video(model_path, frames_arr):
    print(f"\nLoading model: {model_path}")
    model_service = ModelService()
    model = model_service._build_model()
    model.load_weights(model_path)
    
    preds = model.predict(frames_arr, verbose=1)
    
    # preds shape is (30, 14)
    frame_winners_indices = np.argmax(preds, axis=1)
    
    # Calculate average probabilities across the 30 frames
    avg_preds = np.mean(preds, axis=0)
    final_winner_idx = np.argmax(avg_preds)
    
    result = {
        "final_prediction": CLASS_NAMES[final_winner_idx],
        "final_confidence": float(avg_preds[final_winner_idx]),
        "frame_counts": {c: 0 for c in CLASS_NAMES},
        "frame_percentages": {c: 0.0 for c in CLASS_NAMES},
        "average_probabilities": {c: float(avg_preds[i]) for i, c in enumerate(CLASS_NAMES)},
    }
    
    for idx in frame_winners_indices:
        result["frame_counts"][CLASS_NAMES[idx]] += 1
        
    for c in CLASS_NAMES:
        result["frame_percentages"][c] = (result["frame_counts"][c] / len(frames_arr)) * 100
        
    return result

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", required=True)
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--prefix", required=False, default="candidate")
    args = parser.parse_args()
    
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Extracting 30 frames from {args.video}...")
    frames = VideoService.extract_frames(args.video, 30)
    frames_arr = np.array(frames)
    print(f"Extracted shape: {frames_arr.shape}")
    
    baseline_res = evaluate_video(args.baseline, frames_arr)
    candidate_res = evaluate_video(args.candidate, frames_arr)
    
    ra_diff = candidate_res["frame_counts"]["RoadAccidents"] - baseline_res["frame_counts"]["RoadAccidents"]
    nv_diff = candidate_res["frame_counts"]["NormalVideos"] - baseline_res["frame_counts"]["NormalVideos"]
    
    md = "# Media2.mp4 Inference Comparison\n\n"
    md += f"- **Video:** `{args.video}`\n"
    md += f"- **Frames Processed:** 30\n\n"
    
    md += "## 1. Summary Comparison\n\n"
    md += "| Metric | Baseline | Candidate | Difference |\n"
    md += "|---|---|---|---|\n"
    md += f"| Final Prediction | {baseline_res['final_prediction']} | {candidate_res['final_prediction']} | - |\n"
    md += f"| Final Confidence | {baseline_res['final_confidence']*100:.2f}% | {candidate_res['final_confidence']*100:.2f}% | {(candidate_res['final_confidence'] - baseline_res['final_confidence'])*100:+.2f}% |\n"
    md += f"| RoadAccidents Frames | {baseline_res['frame_counts']['RoadAccidents']} | {candidate_res['frame_counts']['RoadAccidents']} | {ra_diff:+} |\n"
    md += f"| NormalVideos Frames | {baseline_res['frame_counts']['NormalVideos']} | {candidate_res['frame_counts']['NormalVideos']} | {nv_diff:+} |\n\n"
    
    md += "## 2. Detailed Breakdown\n\n"
    md += "### Frame Predictions (out of 30)\n\n"
    md += "| Class | Baseline Count | Baseline % | Candidate Count | Candidate % |\n"
    md += "|---|---|---|---|---|\n"
    for c in CLASS_NAMES:
        bc = baseline_res['frame_counts'][c]
        bp = baseline_res['frame_percentages'][c]
        cc = candidate_res['frame_counts'][c]
        cp = candidate_res['frame_percentages'][c]
        if bc > 0 or cc > 0:
            md += f"| {c} | {bc} | {bp:.1f}% | {cc} | {cp:.1f}% |\n"
            
    md += "\n### Average Probabilities\n\n"
    md += "| Class | Baseline Prob | Candidate Prob |\n"
    md += "|---|---|---|\n"
    for c in CLASS_NAMES:
        bp = baseline_res['average_probabilities'][c]
        cp = candidate_res['average_probabilities'][c]
        if bp > 0.01 or cp > 0.01:
            md += f"| {c} | {bp*100:.2f}% | {cp*100:.2f}% |\n"
            
    prefix = getattr(args, 'prefix', 'candidate')
    md_file = out_dir / f"media2_baseline_vs_{prefix}.md"
    json_file = out_dir / f"media2_baseline_vs_{prefix}.json"
    
    with open(md_file, "w") as f:
        f.write(md)
        
    with open(json_file, "w") as f:
        json.dump({"baseline": baseline_res, prefix: candidate_res}, f, indent=2)
        
    print(f"\nSaved report to: {md_file}")
    print(f"Saved JSON to: {json_file}")
    
if __name__ == "__main__":
    main()

import os
import sys
import json
import argparse
from pathlib import Path
import cv2
import numpy as np
import tensorflow as tf
from tensorflow.keras.applications.resnet50 import preprocess_input

BASE_BACKEND = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(BASE_BACKEND))

from utils.constants import CLASS_NAMES
from services.model_service import ModelService

def extract_frames(video_path, num_frames=30):
    cap = cv2.VideoCapture(str(video_path))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if total_frames <= 0:
        return np.array([])
        
    step = max(1, total_frames // num_frames)
    frames = []
    
    for i in range(num_frames):
        frame_id = i * step
        if frame_id >= total_frames:
            frame_id = total_frames - 1
            
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_id)
        ret, frame = cap.read()
        if ret:
            frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            frame = cv2.resize(frame, (224, 224))
            frames.append(frame)
            
    cap.release()
    return np.array(frames)

def get_final_prediction(model, frames):
    if len(frames) == 0:
        return "Unknown", 0.0
        
    x = preprocess_input(frames.astype(np.float32))
    preds = model.predict(x, verbose=0)
    
    avg_preds = np.mean(preds, axis=0)
    best_idx = np.argmax(avg_preds)
    
    return CLASS_NAMES[best_idx], float(avg_preds[best_idx])

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", required=True)
    parser.add_argument("--candidate", required=True)
    parser.add_argument("--video-dir", required=True)
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    
    videos = [
        ("NormalVideos", "Normal_Videos001_x264.mp4"),
        ("NormalVideos", "Normal_Videos002_x264.mp4"),
        ("NormalVideos", "Normal_Videos004_x264.mp4"),
        ("NormalVideos", "Normal_Videos005_x264.mp4"),
        ("NormalVideos", "Normal_Videos007_x264.mp4"),
        ("RoadAccidents", "RoadAccidents001_x264.mp4"),
        ("Shooting", "Shooting001_x264.mp4"),
        ("Fighting", "Fighting002_x264.mp4"),
        ("Explosion", "Explosion001_x264.mp4"),
        ("Arson", "Arson001_x264.mp4")
    ]
    
    video_dir = Path(args.video_dir)
    
    print("Loading Baseline model...")
    ms = ModelService()
    baseline = ms._build_model()
    baseline.load_weights(args.baseline)
    
    print("Loading Candidate model...")
    candidate = ms._build_model()
    candidate.load_weights(args.candidate)
    
    results = []
    
    for cls, fname in videos:
        vpath = video_dir / cls / fname
        print(f"Processing {fname} ({cls})...")
        frames = extract_frames(vpath)
        
        if len(frames) == 0:
            print(f"Warning: Failed to extract frames from {fname}")
            continue
            
        b_cls, b_conf = get_final_prediction(baseline, frames)
        c_cls, c_conf = get_final_prediction(candidate, frames)
        
        b_correct = (b_cls == cls)
        c_correct = (c_cls == cls)
             
        results.append({
            "video": fname,
            "actual": cls,
            "baseline_pred": b_cls,
            "baseline_conf": b_conf,
            "baseline_correct": b_correct,
            "candidate_pred": c_cls,
            "candidate_conf": c_conf,
            "candidate_correct": c_correct
        })
        
    md = "# Real Video Sanity Check Evaluation\n\n"
    md += "| Video | Actual Class | Baseline Prediction | Baseline Confidence | Full14_v1 Prediction | Full14_v1 Confidence |\n"
    md += "|---|---|---|---|---|---|\n"
    
    norm_b = 0
    norm_c = 0
    anom_b = 0
    anom_c = 0
    
    for r in results:
        md += f"| {r['video']} | {r['actual']} | {r['baseline_pred']} | {r['baseline_conf']:.2%} | {r['candidate_pred']} | {r['candidate_conf']:.2%} |\n"
        
        if r['actual'] == 'NormalVideos':
            if r['baseline_correct']: norm_b += 1
            if r['candidate_correct']: norm_c += 1
        else:
            if r['baseline_correct']: anom_b += 1
            if r['candidate_correct']: anom_c += 1
            
    md += "\n## Summary\n\n"
    md += f"**Normal videos:**\n- Baseline correct: {norm_b} / 5\n- Full14_v1 correct: {norm_c} / 5\n\n"
    md += f"**Anomaly videos:**\n- Baseline correct: {anom_b} / 5\n- Full14_v1 correct: {anom_c} / 5\n\n"
    md += f"**Overall:**\n- Baseline correct: {norm_b + anom_b} / 10\n- Full14_v1 correct: {norm_c + anom_c} / 10\n"

    with open(out_dir / "real_video_sanity_check.md", "w") as f:
        f.write(md)
        
    with open(out_dir / "real_video_sanity_check.json", "w") as f:
        json.dump(results, f, indent=2)

    print(f"Saved results to {out_dir}")

if __name__ == "__main__":
    main()

# Kaggle guide — VioDetect v3 feature extraction

This guide takes you from zero to the feature archive on your D: drive. You do not upload
any videos: the notebook downloads each video from Hugging Face, extracts its features,
and deletes it again.

| You run | Mode | Time (est.) | You download |
|---|---|---|---|
| Step 6 — timing test | `MODE = "timing"` (20 videos) | 10–20 min | `run_summary_timing.json` (+ small `features_v3_timing.tar`) |
| Step 7 — full run | `MODE = "full"` (~1,450 videos) | measured in Step 6 | `features_v3_full.tar` (est. 200–400 MB) |

The notebook is `backend/training/v3/kaggle/viodetect_v3_features.ipynb` in the repo.

---

## Step 1 — Kaggle account (one time)

1. Go to <https://www.kaggle.com> and **Register** (Google sign-in is fine).
2. **Verify your phone number.** Without it, Kaggle turns off GPU and Internet.
   Click your profile picture (top right) → **Settings** → **Phone verification** → enter your number and the SMS code.

## Step 2 — Hugging Face token (one time)

The videos and models are public, but a token avoids download rate limits.

1. Sign up or log in at <https://huggingface.co>.
2. Profile picture → **Settings** → **Access Tokens** → **Create new token**.
3. Token type: **Read**. Name: `kaggle-viodetect`. Click **Create token**.
4. Copy the token (it starts with `hf_`). Keep it private: never paste it into the notebook code.

## Step 3 — Import the notebook

1. On Kaggle, click **+ Create** (top left) → **New Notebook**.
2. In the notebook editor menu, click **File** → **Import Notebook**.
3. Upload `D:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\training\v3\kaggle\viodetect_v3_features.ipynb`, then click **Import**.
4. Rename it at the top left to `viodetect-v3-features`. You will need this name in Step 8.

## Step 4 — Turn on GPU and Internet

In the editor's **right-hand panel** (click the `|<` arrow at the top right if it is hidden), open **Session options**:

1. **Accelerator** → **GPU T4 x2**. Confirm the pop-up.
2. **Internet** → **On**. If this is greyed out, Step 1.2 (phone verification) is not done.

This panel also shows how much **GPU quota** is left. Kaggle gives about 30 GPU hours per week.

## Step 5 — Add your token as a Secret

1. In the editor menu, click **Add-ons** → **Secrets**.
2. Click **+ Add Secret**. **Label:** `HF_TOKEN` (exactly like this). **Value:** paste your `hf_...` token.
3. Click **Save**, and make sure the **checkbox next to `HF_TOKEN` is ticked**, which attaches it to this notebook. Close the dialog.

## Step 6 — Timing test (20 videos)

1. In the first code cell (section 1), leave `MODE = "timing"`.
2. Click **Run All** in the top toolbar.
3. Watch the cells. You should see:
   - Section 2: a line with `Tesla T4`.
   - Section 3: `CUDA: True`. Red pip lines such as *"ERROR: pip's dependency resolver does not currently take into account…"* are harmless.
   - Section 4: `HF_TOKEN loaded from Kaggle Secrets.`
   - Section 6: one line per video, like `[3/20] OK Arson012_x264 | 25 MB dl 1.2s dec 3.4s gpu 0.9s | ...`.
   - Section 7: a JSON block with the `timing` numbers and a **sanity table**. The table shows each video's class next to VideoMAE's top Kinetics actions and X-CLIP's zero-shot guess. It is only a sanity check, not a result.
4. **Send me the whole output of section 7.** You can also download `run_summary_timing.json`: right panel → **Output** (`/kaggle/working`) → hover the file → ⋮ → **Download**.
5. **Stop the session** to save GPU quota: the **power icon / Stop session** at the top right.

I use the measured numbers to estimate the full run, and we decide on `WORKERS` / `MAX_HOURS` before Step 7.

## Step 7 — Full run (runs in the background, browser can be closed)

1. Change the first code cell to `MODE = "full"`.
2. Click **Save Version** (top right) → choose **Save & Run All (Commit)** → **Save**.
3. Kaggle now runs the whole notebook on its servers for up to 12 hours. You can close the tab.
   To check progress: open the notebook → **Version history** / the bell icon (**View active events**), then click the running version to see its log.
4. When the version shows **Succeeded**, open it → **Output** tab → download **`features_v3_full.tar`** and **`run_summary_full.json`**.

## Step 8 — If the run stopped before finishing

The notebook stops itself after `MAX_HOURS = 11` and still saves the `.tar`. You will see
`Reached --max-hours ... stopping cleanly` in the log and `"stopped_early": true` in the summary.
To continue:

1. Open the notebook in the editor (**Edit**).
2. Right panel → **Add Input** (or **+ Add Data**) → **Your Work** / **Notebook Output Files** → select **viodetect-v3-features** → **Add**.
   The previous `.tar` now appears under `/kaggle/input/...`.
3. **Save Version** → **Save & Run All (Commit)** again.
   The notebook unpacks the previous archive, skips every finished video, processes the rest, and writes a new, complete `features_v3_full.tar`. Download only the newest one.

If a run fails completely (red **Error**), open its log, copy the last ~30 lines, and send them to me. Earlier saved versions are not affected.

## Step 9 — Put the features on D:

1. Move the downloaded `features_v3_full.tar` to
   `D:\kiran\VioDetect-CNN-main\VioDetect-CNN-main\backend\training\v3\`
2. Open **PowerShell** in that folder and run:

   ```powershell
   tar -xf features_v3_full.tar
   ```

   You now have:

   ```
   backend\training\v3\features\videomae_base_k400\<video_id>.pt
   backend\training\v3\features\siglip2_base_224\<video_id>.pt
   backend\training\v3\features\xclip_b32_zeroshot\<video_id>.pt
   backend\training\v3\features\_logs\<run_id>\  (run.log, extraction_log.jsonl, run_summary.json)
   ```

3. Tell me. I verify counts, shapes and errors against the Phase 1 manifest. The `.tar` and `features/` folder are git-ignored.

---

## Stronger features: SigLIP2-so400m (Phase 4)

Same account, token and settings as above. Only the notebook and the output names change.

| You run | Mode | Time | You download |
|---|---|---|---|
| Timing test | `MODE = "timing"` (20 videos, 1 GPU) | ~15–25 min (incl. ~4.5 GB model download) | `run_summary_timing_*.json` |
| Full run | `MODE = "full"` (1,450 videos, both GPUs) | **estimate** ~2 h (decided after the timing test) | `features_v3_so400m_full_s0.tar` + `..._s1.tar` |

1. **Import** `backend\training\v3\kaggle\viodetect_v3_features_so400m.ipynb` as a *new* notebook (Step 3), name it `viodetect-v3-so400m`.
2. **Session options:** GPU **T4 x2**, Internet **On** (Step 4). **Secrets:** tick `HF_TOKEN` (Step 5).
3. **Timing test:** leave `MODE = "timing"`, click **Run All**. In section 3 you should see `GPUs: 2`.
   Section 6 prints one progress line per minute; section 7 prints the JSON summary.
4. **Send me the whole output of section 7**, then **Stop session** (power icon). I check the
   embeddings and turn the measured times into a full-run estimate before you start it.
5. **Full run (only after we agree on the estimate):** `MODE = "full"` → **Save Version** →
   **Save & Run All (Commit)**. Both GPUs work in parallel (`SHARDS = 2`); each writes its own `.tar`.
6. When it shows **Succeeded**: Output tab → download **both** `features_v3_so400m_full_s0.tar`
   and `features_v3_so400m_full_s1.tar` (+ the `run_summary_full_*.json` files).
7. Put both tars in `backend\training\v3\` and tell me. I verify and unpack them
   (they add a `features\siglip2_so400m_384\` folder next to the existing ones).

If the run stops early (`"stopped_early": true`), resume exactly as in Step 8 with this notebook's output attached.

---

## Person-centric crops (Phase 5 b)

For each of the 4 SigLIP frames per segment, an RT-DETR R50 person detector (`PekingU/rtdetr_r50vd_coco_o365`, pinned revision, **Apache-2.0**, no AGPL code) finds the people. The notebook then crops one square around all of them (15% margin) and encodes the crop with the **same SigLIP2-B** model as `siglip2_base_224`. Frames with no person are encoded whole and flagged.

The output folder is `siglip2_base_224_person`. It holds the embedding [32, 768] per video, plus the crop boxes and the number of people found per frame.

Same account, token and settings as above.

| You run | Mode | Time (**estimate**) | You download |
|---|---|---|---|
| Timing test | `MODE = "timing"` (20 videos, 1 GPU) | ~10–20 min (incl. ~0.2 GB detector + ~0.4 GB SigLIP2-B download) | `run_summary_timing_*.json` |
| Full run | `MODE = "full"` (1,450 videos, both GPUs) | ~0.7–1.2 h; decided after the timing test | `features_v3_person_full_s0.tar` + `..._s1.tar` |

1. **Import** `backend\training\v3\kaggle\viodetect_v3_features_person.ipynb` as a *new* notebook (Step 3). Name it `viodetect-v3-person`.
2. **Session options:** GPU **T4 x2**, Internet **On** (Step 4). **Secrets:** tick `HF_TOKEN` (Step 5).
3. **Timing test:** leave `MODE = "timing"` and click **Run All**.
   - Section 7 prints the JSON summary.
   - For each test video it also prints a line like `Fighting ... frames with a person=88%`.
   - Expect a high percentage for Fighting, Assault, Abuse, Robbery and Shoplifting. Expect lower values for Explosion, Arson and empty-road RoadAccidents.
4. **Send me the whole output of section 7**, then **Stop session**. I check the crops and the timing before you start the full run.
5. **Full run (only after we agree on the estimate):** set `MODE = "full"`, then **Save Version** → **Save & Run All (Commit)**.
6. When it shows **Succeeded**: Output tab → download **both** `features_v3_person_full_s0.tar` and `features_v3_person_full_s1.tar`, plus the `run_summary_full_*.json` files.
7. Put them in `backend\training\v3\` and tell me. I'll verify them (counts, shapes, revisions, and frame sampling identical to `siglip2_base_224`) and unpack them into `features\siglip2_base_224_person\`.

Resume after an early stop works as in Step 8.

---

## Troubleshooting

| Symptom | Fix |
|---|---|
| `AssertionError: GPU is OFF` | Step 4.1, then **Run All** again |
| Internet toggle greyed out / `ConnectionError` | Phone verification (Step 1.2) and Internet **On** (Step 4.2) |
| `WARNING: no HF_TOKEN secret attached` | Step 5: the label must be exactly `HF_TOKEN` and the checkbox must be ticked |
| Many `429` / `download failed` errors | Same as above (token missing). Failed videos are retried automatically on the next resume run |
| `ERROR <video_id>: ...` for a few videos | Recorded in `extraction_log.jsonl`; the run continues. I review them after download |
| Out of GPU quota | Wait for the weekly reset (shown in Session options), then resume with Step 8 |
| Kaggle UI labels look different | Kaggle renames menus occasionally. Look for the same idea (Accelerator, Internet, Secrets, Save Version, Add Input) or send me a screenshot |

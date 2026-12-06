# VioDetect v3 — Step 4: RWF-2000 and NTU CCTV-Fights (access, licence, use)

Status: 2026-12-06. **Not pursued** (decision 2026-12-06): both datasets need an access request (RWF-2000: email the authors, files currently withdrawn; CCTV-Fights: institutional email and faculty supervisor). Nothing was requested or downloaded. This page is kept as a record of what was checked and of the plan, in case that changes.

The information below was read from the official pages on 2026-12-06. Neither page shows a "last updated" date.

## 1. RWF-2000

**Official source:** <https://github.com/mchengny/RWF2000-Video-Database-for-Violence-Detection>. The paper is Cheng, Cai, Li, "RWF-2000: An Open Large Scale Video Database for Violence Detection", ICPR 2020 (arXiv 1911.05913).

**Access today: no public download.**
- The README says the video files are currently not available on the site "for privacy issues".
- It lists no form, agreement sheet or contact.
- The Hugging Face page `SMIIP-lab/RWF-2000` is **empty**: it holds no files and only links back to the GitHub repo. Nothing on it ties it to the authors, so it is not a usable source.
- Third-party copies (Kaggle, Roboflow and others) are mirrors. The licence forbids redistribution, so they are **not** used.

**The only official route:** ask the authors (SMIIP Lab, Duke Kunshan University) directly.
1. Find the corresponding author's email on page 1 of the paper, arXiv 1911.05913. I have not copied an address here, because I couldn't confirm it is current.
2. Send a short request covering:
   - who you are and your institution or supervisor;
   - the purpose (academic, non-commercial violence-classification research);
   - that you accept the README licence;
   - **the question:** may the videos be processed on a cloud GPU, Kaggle *private* dataset only, with no sharing? See §3.
3. Approval time: **not stated anywhere.** Because the README says the files are withdrawn, there may be no reply at all. Plan step 4 so that it works without RWF-2000.

**Licence (README, "License"):**
- Without SMIIP Lab approval, the database may not be modified or redistributed.
- Without SMIIP Lab approval, it may not be used commercially.
- It may not be used in ways that harm mental health or personal privacy.
- Papers must cite the ICPR paper.

**Contents (README):**
- 2,000 clips of ≤ 5 s at 30 fps, from YouTube surveillance footage.
- Two classes, Fight / NonFight, with clip-level labels only.
- An official train/val split, de-duplicated across the two.
- Not stated: resolution, file size, exact split counts.

## 2. NTU CCTV-Fights

**Official source:** <https://rose1.ntu.edu.sg/dataset/cctvFights/>, ROSE Lab, Nanyang Technological University. The paper is Perez, Kot, Rocha, "Detection of Real-world Fights in Surveillance Videos", IEEE ICASSP 2019.

**Who can get it (the page's Terms & Conditions):**
- **Only researchers on a formal research or academic project with a faculty supervisor.** Independent or personal projects are not accepted.
- You need an **institutional email address**. Personal addresses such as Gmail are not accepted.
- You also need your **supervisor's institutional email**.

**Steps:**
1. Sign up at <https://rose1.ntu.edu.sg/register> with the institutional email.
2. Open <https://rose1.ntu.edu.sg/dataset/cctvFights/request>, fill in the request form (including the supervisor's details) and accept the Release Agreement.
3. Wait for ROSE Lab to validate the request. Approval time is **not stated**.
4. Once approved, you have **30 days** to download, according to the ROSE site. Total size is about 7.2 GB, so it is under the 20 GB rule. I still ask before downloading.

**Licence (Release Agreement, as stated on the page):**
- Academic research only, non-commercial, free for educational or research institutes.
- Without ROSE Lab's express permission: no redistribution, no derivative or new dataset for public release, no commercial use.
- **A single backup on another of your university's computers** is the only copy allowed.
- Images of subjects may appear only as demonstrations in academic publications and presentations.
- You indemnify ROSE Lab.
- Publications must include the acknowledgement: *"(Portions of) the research in this paper used the NTU CCTV-Fights Dataset made available by the ROSE Lab at the Nanyang Technological University, Singapore."* They must also cite the ICASSP 2019 paper.
- The page also says ROSE Lab "cannot guarantee the availability of YouTube video links". Part of the data may be delivered as links; I'll check after approval.

**Contents:**
- 1,000 videos, 17.68 h, 2,414 fight instances.
- The **CCTV** subset has 280 videos (8.54 h, 5 s–12 min, mean ~2 min).
- The **non-CCTV** subset has 720 videos (9.13 h, mostly mobile phone, some dash-cam, drone and helicopter footage).
- Fights are annotated at frame level with a start and end for each instance.
- Not stated: split, resolution, fps, annotation file format.

## 3. Where the features are extracted

Both licences restrict copies. CCTV-Fights explicitly allows only one backup on a university computer. Uploading the videos to Kaggle, even as a private dataset, is therefore **not allowed without written permission**. I'll ask for that permission in the request.

- **With permission:** extract on Kaggle with the same notebook and the same model revisions as the UCF features.
- **Without permission:** extract on the laptop, as one heavy job at a time (hidden scheduled task). SigLIP2-B takes ~0.6 s per segment on the MX450 (measured, Phase 3). So:
  - CCTV-Fights at 16 segments per video (1,000 videos) ≈ **2.7 h**;
  - RWF-2000 at 8 segments per clip (2,000 clips) ≈ **2.7 h**.
  These are estimates, not measurements. so400m features for q2 would take ~20× longer on the MX450 (§4.3 ratio), so locally I'd only extract SigLIP2-B unless you decide otherwise.

## 4. Label mapping (proposal)

| source | content | label used in training |
|---|---|---|
| RWF-2000 Fight | violent clip, kind not given (fights, plus some assaults) | **Violence group (partial label):** loss = −log(p_Fighting + p_Assault + p_Abuse). It doesn't force a specific class, because RWF doesn't say which. |
| RWF-2000 NonFight | non-violent surveillance clip | **Hard negative for Violence:** loss = −log(1 − P(Violence)). It is *not* labelled NormalVideos, because a NonFight clip could still show theft, an accident and so on. |
| CCTV-Fights, inside an annotated fight interval | a fight | **Fighting** (full class label), once I've confirmed from the annotation docs that their "fight" means a mutual physical fight. Otherwise the Violence-group partial label, as for RWF. |
| CCTV-Fights, outside every fight interval, with a ±3 s margin around each boundary | same scene and people, no fight | **Hard negative for Violence**, as for RWF NonFight. These are the hardest negatives: same camera, same people, crowd movement and arguing. The margin keeps out the build-up and aftermath, which are ambiguous. |
| Segments inside the ±3 s margin | ambiguous | not used |

Why partial labels instead of mapping fight → Fighting:
- Our weakest confusion is *inside* the Violence group (Fighting ↔ Assault ↔ Abuse, Phase 5).
- Labelling every RWF fight as Fighting would teach the head that assault-like clips are Fighting. That would make Assault worse.
- The group loss improves "is this violence?" without corrupting the class boundary.
- Only CCTV-Fights' clean fight intervals feed the Fighting class itself.

**How the hard negatives are used:**
- External clips enter **training only**, as extra rows weighted by a mixing ratio. The weight is chosen on UCF validation, with candidate values fixed in advance (e.g. 0.25 / 0.5 / 1.0).
- Batches are balanced so that external data never outnumbers UCF.
- The CCTV-Fights negatives come from the **same videos** as their positives. Each video is used as a whole, either in train or in validation, never split across both.

**What stays untouched:**
- UCF AR test folds and Anomaly_Test: no external clip is added to them. They are scored once, after the choice, as before.
- Selection is on UCF validation (macro-F1, plus Fighting / Assault / Abuse F1 reported).
- RWF-2000's official val split and a held-out CCTV-Fights split are reported **separately** as secondary results ("does fight detection transfer?"). They are never used for selection.

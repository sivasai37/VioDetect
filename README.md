# VioDetect

Crime and violence detection for recorded CCTV clips, with a control-room web console.

- **Backend:** Flask + PyTorch. SigLIP2 video features with small trained heads, in two modes: *fast* (about 13 s per video on a 2 GB laptop GPU) and *accurate* (about 1.5 min). It flags violent / crime clips, gives the top-3 of the 13 UCF-Crime classes, and draws a timeline of where in the clip the model reacts most.
- **Console:** React + Vite + Tailwind. Monitoring wall, incident pages with player, timeline and snapshot, incident log, operations dashboard, Telegram / e-mail / browser alerts, dark and light theme.
- **Measured** on UCF-Crime's held-out test set (290 videos): it flags 92–94% of crimes, at 6.7–10% false alarms on normal videos. It was trained on UCF-Crime CCTV only, so other footage can give false alarms.

**Full documentation, setup and results:** [`VioDetect-CNN-main/README.md`](VioDetect-CNN-main/README.md)

Licence: MIT for the code ([`LICENSE`](LICENSE)). UCF-Crime and the SigLIP2 models keep their own licences; neither is included here.

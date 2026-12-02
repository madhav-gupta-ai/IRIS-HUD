# IRIS HUD

**A smart-glasses style heads-up display that recognises the people around you and tracks their attention.**

IRIS HUD overlays a video or webcam stream with who each person is, what emotion they show, where they are looking and what they are saying. Faces are identified with open-set face recognition: a small Siamese projection head trained with contrastive loss on top of FaceNet embeddings, which names a handful of known people and labels everyone else "Stranger". Gaze estimation (Gazelle) is linked to a YOLOv8 object detector fine-tuned on everyday objects, so the HUD can say what a person is looking at. Live subtitles come from Faster-Whisper.

Course project for **CSC_51073 Image Analysis and Computer Vision (2025)** at **École Polytechnique, Paris**, taught by **Professor Mathieu Brédif**. 
Full project report included and available at [report/report.pdf](report/report.pdf), with the slides at [report/presentation.pdf](report/presentation.pdf).

Built by Laiba Asmatullah and Madhav Gupta.

<p align="center">
  <img src="assets/demo.gif" alt="IRIS HUD demo: face ID, emotion, gaze status and live subtitles over a video" width="360">
</p>
<p align="center"><a href="demo.mp4">Demo video with sound (demo.mp4)</a></p>

## How it works

```mermaid
flowchart LR
    F[Frame] --> FD[YOLOv8n face detector]
    F --> OD[YOLOv8s object detector<br/>Dollar Street, 94 classes]
    FD --> ID[FaceNet + Siamese head<br/>name or Stranger]
    FD --> EM[FER emotion]
    FD --> GZ[Gazelle gaze heatmap]
    GZ --> AT{gaze point inside<br/>an object box?}
    OD --> AT
    A[Audio] --> WH[Faster-Whisper subtitles]
    ID & EM & AT & WH --> HUD[HUD overlay]
```

Face recognition works in two stages. Offline, every photo of a known person is orientation-corrected, aligned on the eye line with RetinaFace landmarks, cropped to 160×160 and embedded with FaceNet (InceptionResnetV1, VGGFace2) into 512 dimensions. A two-layer MLP (512 → 256 → 128, L2-normalised output) is trained on pairs of these embeddings with contrastive loss, and each person's prototype is the mean of their projected training embeddings. At run time a detected face is projected the same way and matched to the nearest prototype. If its similarity, `100 · max(0, 1 − d/2)`, falls below a tuned threshold it is labelled "Stranger".

Optuna tunes the head and the threshold together. It maximises macro-F1 over the known people plus a "Stranger" class on validation data, with a penalty whenever more than 5% of validation strangers are accepted as known.

| Stage | Model | Runs |
| --- | --- | --- |
| Face detection | YOLOv8n-face | every frame (live), every 3rd frame (video) |
| Face ID | FaceNet + Siamese head | same as face detection |
| Emotion | FER (7 classes) | same as face detection |
| Gaze → object | Gazelle (DINOv2 ViT-B/14) + YOLOv8s | video mode only, every 3rd frame |
| Subtitles | Faster-Whisper `small` (video), `tiny` (live) | whole track (video), 3 s chunks (live) |

## Setup

Python 3.12:

```
pip install -r requirements.txt
```

The face detector is a separate download (see [models/README.md](models/README.md)). The other pretrained models download themselves on first use. The object detector `models/best.pt` ships with the repo. Face recognition needs a gallery trained on your own photos. Until one exists the HUD runs without names. On Linux, live mode also needs PortAudio (`sudo apt install libportaudio2`).

## Usage

Run the HUD:

```
python -m src.hud_video --video clip.mp4                 # writes results/clip_hud.mp4
python -m src.hud_video --video clip.mp4 --output out.mp4
python -m src.hud_live                                   # webcam, press q to quit
python -m src.hud_live --camera 1
```

Train face recognition on your own people (folder layout in [data/README.md](data/README.md)):

```
python -m src.prepare_faces                # split, augment, FaceNet embeddings -> data/emb_csv/
python -m src.train_faceid --trials 50     # Optuna search + final fit -> models/faceid/
python -m src.baseline                     # same evaluation with plain FaceNet prototypes
```

| Option | Meaning |
| --- | --- |
| `--video` | input video for `src.hud_video` (required) |
| `--output` | output video (default: `results/<video name>_hud.mp4`) |
| `--camera` | webcam index for `src.hud_live` (default: 0) |
| `--dataset` | face photos for `src.prepare_faces` (default: `data/faces`) |
| `--trials` | Optuna trials for `src.train_faceid` (default: 50) |
| `--seed` | split, augmentation and tuning seed (default: 33) |

## Notebooks

- [yolo_object_training.ipynb](notebooks/yolo_object_training.ipynb): converts the Dollar Street annotations to YOLO format and trains YOLOv8s on them (written for Google Colab, outputs cleared)

## Results

Face recognition was evaluated on a private dataset of 10 known people (920 photos) and 50 strangers. Known people were split 60/20/20 and the strangers 50/50 into validation and test. The whole pipeline was run five times and the table gives the mean test results. The baseline matches against prototypes built directly from FaceNet embeddings, with its threshold tuned the same way.

| Metric (%) | FaceNet baseline | FaceNet + Siamese head |
| --- | ---: | ---: |
| Known vs stranger accuracy | 90.49 | 91.82 |
| Known vs stranger macro-F1 | 83.74 | 83.94 |
| Overall accuracy | 91.34 | 92.08 |
| Overall macro-F1 | 91.72 | 93.05 |

The trained head comes out ahead on all four metrics, but by at most 1.3 points, which is within what a dataset this small can resolve. The clearer change is in the threshold. The head's mean stranger threshold is 94.66% similarity, against 57.50% for the baseline, so known people sit much closer to their own prototype after training.

The object detector that ships in `models/best.pt` was trained for 20 epochs and scores precision 0.433, recall 0.219, mAP50 0.199 and mAP50-95 0.135 on the Dollar Street validation split. The longer 50-epoch run described in the [report](report/report.pdf) reached mAP50 0.379 on the test split, but those weights are not included here. In both runs the detector is reliable for a few classes, such as teeth, palms, glasses and wrist watches, and weak for others, such as bowls, toys and pet food. On CPU, Gazelle takes 0.5–1 s per face. That is why gaze runs only in video mode.

## Disclaimer on responsible use

IRIS HUD identifies people from their faces. It was built for a university course, and the face data behind it was collected with consent and is not published. Do not use this project to identify or track people who have not agreed to it.

## License

The code is released under the [MIT License](LICENSE), © 2025 Laiba Asmatullah and Madhav Gupta. The Dollar Street dataset and the pretrained models used here remain the property of their respective owners, and the downloaded `yolov8n-face.pt` is distributed under GPL-3.0.

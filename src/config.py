"""Paths and constants shared by every module. Run modules from the repo root: python -m src.<module>."""

from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]

# ---------------- Models ----------------
MODELS_DIR = ROOT / "models"
OBJECT_MODEL = MODELS_DIR / "best.pt"              # YOLOv8s fine-tuned on Dollar Street (95 classes)
FACE_DET_MODEL = MODELS_DIR / "yolov8n-face.pt"    # YOLOv8n face detector (see models/README.md)
FACEID_DIR = MODELS_DIR / "faceid"                 # written by src.train_faceid
FACEID_MODEL = FACEID_DIR / "siamese_model.pt"
FACEID_PROTOTYPES = FACEID_DIR / "prototypes.csv"
GAZELLE_REPO = "fkryan/gazelle"
GAZELLE_MODEL = "gazelle_dinov2_vitb14_inout"

# ---------------- Face-ID data ----------------
DATA_DIR = ROOT / "data"
DATASET_DIR = DATA_DIR / "faces"          # one sub-folder per person (folder name = identity)
SPLITS_DIR = DATA_DIR / "splits"
EMB_DIR = DATA_DIR / "emb_csv"
STRANGERS_FOLDER = "Strangers"            # unseen people, used only to tune/evaluate the stranger threshold
ONLINE_FOLDER = "Online"                  # optional: a person held out entirely (kept for later online learning)
IMG_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif"}

# ---------------- Outputs ----------------
RESULTS_DIR = ROOT / "results"

# ---------------- Misc ----------------
SEED = 33
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

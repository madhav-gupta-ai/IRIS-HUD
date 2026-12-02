import cv2
import torch

from src import config
from src.faceid.face_embedder import FaceNetRetinaEmbedder
from src.faceid.contrastive_siamese import Siamese

_embedder = None
_siamese = None
_available = None


def _load():
    """Load FaceNet + the trained Siamese head once. Returns False if no face-ID model has been trained yet."""
    global _embedder, _siamese, _available
    if _available is not None:
        return _available

    if not (config.FACEID_MODEL.exists() and config.FACEID_PROTOTYPES.exists()):
        print(f"[WARN] No face-ID model in {config.FACEID_DIR} - face recognition disabled. "
              "Train one with: python -m src.prepare_faces && python -m src.train_faceid")
        _available = False
        return _available

    _embedder = FaceNetRetinaEmbedder(
        device=config.DEVICE,
        fix_upright_rot90=False  # you already have cropped faces
    )
    _siamese = Siamese(device=config.DEVICE)
    _siamese.load(config.FACEID_MODEL)
    _siamese.load_prototypes(config.FACEID_PROTOTYPES)
    _available = True
    return _available


@torch.no_grad()
def face_recognition(face_bgr):
    """
    Input:
        face_bgr: cropped face image (H, W, 3), BGR (from OpenCV)
    Output:
        dict with "pred" (name or "Stranger"), "distance", "similarity_percent";
        None if the crop is empty or no face-ID model is available
    """
    if face_bgr is None or face_bgr.size == 0 or not _load():
        return None

    # Resize to FaceNet input size
    face_bgr = cv2.resize(face_bgr, (160, 160))

    # Use the ALREADY-developed function
    x = _embedder._to_facenet_tensor(face_bgr).to(_embedder.device)

    # Forward pass
    facenet_emb = _embedder.model(x).squeeze(0)

    # Compare embedding with prototypes
    return _siamese.predict(facenet_emb)

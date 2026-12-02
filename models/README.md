# Models

| File | Committed | What it is |
| --- | --- | --- |
| `best.pt` | yes | YOLOv8s object detector trained on the Dollar Street dataset (94 everyday-object classes), prepared as in `notebooks/yolo_object_training.ipynb`. This checkpoint was trained for 20 epochs with batch size 16. The notebook's own call uses 50 epochs and batch size 64. Validation: precision 0.433, recall 0.219, mAP50 0.199, mAP50-95 0.135. |
| `yolov8n-face.pt` | no, download it | YOLOv8n face detector from [akanametov/yolo-face](https://github.com/akanametov/yolo-face) (GPL-3.0) |
| `faceid/` | no, train it | Siamese projection head + per-person prototypes, written by `python -m src.train_faceid` |

Download the face detector into this folder:

```bash
curl -L -o models/yolov8n-face.pt https://github.com/akanametov/yolo-face/releases/download/1.0.0/yolov8n-face.pt
```

These are downloaded automatically on first use: FaceNet (`facenet-pytorch`, VGGFace2 weights), RetinaFace, FER, Faster-Whisper (`small` for video, `tiny` for live) and Gazelle (`torch.hub`, DINOv2 ViT-B/14).

If `models/faceid/` is missing, the HUD still runs. It just doesn't show names.

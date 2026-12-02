# Data

Nothing in this folder is committed apart from this file. The face dataset used for the project is private (participants consented to private use only), so you bring your own.

## Face-ID dataset layout

Put photos in `data/faces/`, one folder per person. The folder name becomes the label shown on the HUD.

```
data/faces/
├── Alice/          *.jpg / *.png / *.heic   (~50-100 photos each works well)
├── Bob/
├── ...
├── Strangers/      one photo each of people who are NOT in the gallery
└── Online/         (optional) a person held out of training entirely
```

- Each photo should have one prominent face. If there are several, the largest one is used.
- `Strangers/` is used only to tune and test the "Stranger" rejection threshold (half validation, half test). Without it, `src.train_faceid` cannot run.
- Known people are split 60/20/20 into train/val/test. Only the training split is augmented.

## Generated folders

| Path | Written by | Contents |
| --- | --- | --- |
| `data/splits/` | `src.prepare_faces` | JPG copies of the photos, split and augmented |
| `data/emb_csv/` | `src.prepare_faces` | 512-D FaceNet embeddings per split (`folder_name, file_name, e0..e511`) |
| `models/faceid/` | `src.train_faceid` | trained Siamese head and per-person prototypes |
| `results/faceid/` | `src.train_faceid` | Optuna trials, ROC curves |

The object detector in `models/best.pt` was trained on the public [Dollar Street dataset](https://www.kaggle.com/datasets/humansintheloop/dollar-street-dataset). See `notebooks/yolo_object_training.ipynb`.

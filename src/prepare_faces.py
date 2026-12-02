"""
Face-ID data preparation: split the face dataset, augment the training split, and write FaceNet embeddings to CSV.

    python -m src.prepare_faces [--dataset data/faces]

Input:  <dataset>/<Person>/*.jpg|png|heic   (+ optional Strangers/ and Online/ folders, see data/README.md)
Output: data/splits/{train,val,test,online,strangers}/<Person>/*.jpg
        data/emb_csv/<split>_embeddings.csv   (folder_name, file_name, e0..e511)
"""

import argparse
import random
import shutil
from pathlib import Path

import pandas as pd
from tqdm import tqdm
from PIL import Image, ImageOps

# heic support
import pillow_heif
pillow_heif.register_heif_opener()

from src import config
from src.faceid.augmentation import AugmentConfig, augment_training_folder
from src.faceid.face_embedder import FaceNetRetinaEmbedder

SPLITS = ["train", "val", "test", "online", "strangers"]


def split_dataset(dataset_dir: Path, splits_dir: Path, seed: int):
    """Split into train/val/test (60/20/20 per person) + online + strangers. Converts everything to JPG while copying."""
    rng = random.Random(seed)

    shutil.rmtree(splits_dir, ignore_errors=True)
    for split_name in SPLITS:
        (splits_dir / split_name).mkdir(parents=True, exist_ok=True)

    for person_dir in sorted([p for p in dataset_dir.iterdir() if p.is_dir()]):
        person = person_dir.name
        img_paths = sorted([p for p in person_dir.iterdir() if p.is_file() and p.suffix.lower() in config.IMG_EXTS])
        if not img_paths:
            continue

        # Special folders
        if person == config.ONLINE_FOLDER:
            splits = {"online": img_paths}

        elif person == config.STRANGERS_FOLDER:
            splits = {"strangers": img_paths}

        else:
            rng.shuffle(img_paths)
            n = len(img_paths)
            n_train = int(0.6 * n)
            n_val = int(0.2 * n)
            splits = {
                "train": img_paths[:n_train],
                "val": img_paths[n_train:n_train + n_val],
                "test": img_paths[n_train + n_val:],
            }

        for split_name, files in splits.items():
            out_person_dir = splits_dir / split_name / person
            out_person_dir.mkdir(parents=True, exist_ok=True)

            for src in files:
                # load with EXIF transpose (fixes phone rotations), convert to RGB, save JPG
                img = Image.open(src)
                img = ImageOps.exif_transpose(img).convert("RGB")

                out_path = out_person_dir / (src.stem + ".jpg")
                # avoid overwrites if duplicate names exist
                k = 1
                while out_path.exists():
                    out_path = out_person_dir / f"{src.stem}_{k}.jpg"
                    k += 1

                img.save(out_path, format="JPEG", quality=95, optimize=True)

    print("Split done.")
    print("Counts:")
    for split_name in SPLITS:
        count = sum(1 for p in (splits_dir / split_name).rglob("*.jpg"))
        print(f"  {split_name}: {count}")


def write_csv_for_split(embedder: FaceNetRetinaEmbedder, splits_dir: Path, emb_dir: Path, split_name: str):
    split_dir = splits_dir / split_name
    rows = []
    failed = []

    all_imgs = sorted([p for p in split_dir.rglob("*.jpg")])
    if not all_imgs:
        print(f"{split_name}: no images, skipped")
        return

    for img_path in tqdm(all_imgs, desc=f"Embedding {split_name}"):
        person = img_path.parent.name  # folder name = identity

        emb = embedder.embed(str(img_path))
        if emb is None:
            failed.append(str(img_path))
            continue

        vec = emb.detach().float().cpu().numpy()
        row = {"folder_name": person, "file_name": img_path.name}
        for j in range(vec.shape[0]):
            row[f"e{j}"] = float(vec[j])
        rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = emb_dir / f"{split_name}_embeddings.csv"
    df.to_csv(out_csv, index=False)

    if failed:
        (emb_dir / f"{split_name}_failed.txt").write_text("\n".join(failed))
    print(f"{split_name}: saved {len(rows)} embeddings to {out_csv} | failed={len(failed)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", type=Path, default=config.DATASET_DIR, help="folder with one sub-folder per person")
    parser.add_argument("--seed", type=int, default=config.SEED)
    args = parser.parse_args()

    if not args.dataset.is_dir():
        parser.error(f"dataset folder not found: {args.dataset} (see data/README.md)")

    # 1) Split into train/val/test + online + strangers
    split_dataset(args.dataset, config.SPLITS_DIR, args.seed)

    # 2) Augment TRAIN only
    cfg = AugmentConfig(
        flip_prob=0.70,
        brightness_prob=0.15,
        contrast_prob=0.10,
        grayscale_prob=0.05,
        brightness_range=(0.75, 1.25),
        contrast_range=(0.75, 1.25),
    )
    augment_training_folder(config.SPLITS_DIR / "train", cfg=cfg, seed=args.seed, verbose=True)

    # 3) Embeddings -> CSV for every split
    config.EMB_DIR.mkdir(parents=True, exist_ok=True)
    embedder = FaceNetRetinaEmbedder(device=config.DEVICE, pretrained="vggface2")
    for split_name in SPLITS:
        write_csv_for_split(embedder, config.SPLITS_DIR, config.EMB_DIR, split_name)


if __name__ == "__main__":
    main()

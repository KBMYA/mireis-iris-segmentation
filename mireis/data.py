"""Data preparation: match masks to raw images, resize and pad, and split by participant."""
import os
import re
import time
import random
import shutil
import tarfile
import zipfile
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image, ImageOps

Image.MAX_IMAGE_PIXELS = None
try:                                   # only needed if the raw images are HEIC
    import pillow_heif
    pillow_heif.register_heif_opener()
except ImportError:
    pass

# Image names follow DEVICE_SUBJECT_EYE_CAMERA_NUMBER, e.g. IP13_020_R_R_032
# (device IP13, participant 020, right eye, rear camera, image 32).
NAME_RE = re.compile(r"^([A-Za-z0-9]+)_(\d{3})_([LR])_([FR])_(\d+)$")
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".tif", ".tiff"}


def parse_name(stem):
    m = NAME_RE.match(stem)
    if not m:
        return {"device": "?", "subject": None, "eye": None, "camera": None}
    return {"device": m.group(1), "subject": m.group(2), "eye": m.group(3), "camera": m.group(4)}


def extract_masks(zip_path, out_dir):
    """Copy every SegmentationClass PNG of a CVAT (Pascal VOC) export into out_dir."""
    os.makedirs(out_dir, exist_ok=True)
    stems = []
    with zipfile.ZipFile(zip_path) as z:
        for info in z.infolist():
            name = info.filename
            base = os.path.basename(name)
            if (name.startswith("__MACOSX") or base.startswith("._") or "/SegmentationClass/" not in name
                    or not name.lower().endswith(".png")):
                continue
            stem = os.path.splitext(base)[0]
            dst = os.path.join(out_dir, stem + ".png")
            if not os.path.exists(dst):
                with z.open(info) as src, open(dst, "wb") as fh:
                    shutil.copyfileobj(src, fh)
            stems.append(stem)
    return sorted(set(stems))


def list_images(source, unzip_dir):
    """Return ({name without extension: path}, duplicate names) for a folder (with subfolders) or a .zip."""
    if not os.path.exists(source):
        raise FileNotFoundError(f"Raw images not found: {source}. Check raw_source in the Config.")
    if source.lower().endswith(".zip"):
        if not os.path.isdir(unzip_dir) or not os.listdir(unzip_dir):
            print(f"Unzipping {os.path.basename(source)} to the local disk ...")
            with zipfile.ZipFile(source) as z:
                z.extractall(unzip_dir)
        root = unzip_dir
    else:
        root = source
    paths, dups = {}, []
    for dp, _, fns in os.walk(root):
        if "__MACOSX" in dp:
            continue
        for f in fns:
            stem, ext = os.path.splitext(f)
            if ext.lower() in IMAGE_EXTS and not f.startswith("._"):
                if stem in paths:
                    dups.append(stem)
                paths[stem] = os.path.join(dp, f)
    if not paths:
        raise FileNotFoundError(f"No images (.jpg, .jpeg, .png, .heic, .tif) found in {root}.")
    return paths, dups


def load_mask_binary(path):
    """CVAT colour mask: any non-black pixel is iris (True), black is background (False)."""
    return np.asarray(Image.open(path).convert("RGB")).max(axis=2) > 0


def resize_and_pad(img, size, resample):
    """Resize the longer side to `size` (aspect ratio kept) and zero-pad right and bottom to size x size."""
    w, h = img.size
    s = size / max(w, h)
    nw, nh = round(w * s), round(h * s)
    img = img.resize((nw, nh), resample)
    canvas = Image.new(img.mode, (size, size), 0)
    canvas.paste(img, (0, 0))
    return canvas, s, nw, nh


def preprocess_one(job):
    """Resize and pad one image and its mask. Runs in a worker process."""
    stem, img_path, mask_path, out_img, out_mask, size, save_format = job
    try:
        if os.path.exists(out_img) and os.path.exists(out_mask):
            return stem, "skip", None
        m = load_mask_binary(mask_path)
        mh, mw = m.shape
        img = ImageOps.exif_transpose(Image.open(img_path)).convert("RGB")
        rotated = True
        if img.size != (mw, mh):                       # try again without the EXIF rotation
            img = Image.open(img_path).convert("RGB")
            rotated = False
            if img.size != (mw, mh):
                return stem, "size_mismatch", f"image {img.size} vs mask {(mw, mh)}"
        w, h = img.size
        img_r, s, nw, nh = resize_and_pad(img, size, Image.BILINEAR)
        m_r, _, _, _ = resize_and_pad(Image.fromarray(m.astype(np.uint8) * 255), size, Image.NEAREST)
        if save_format == "jpg":
            img_r.save(out_img, quality=95, subsampling=0)
        else:
            img_r.save(out_img)
        m_r.save(out_mask)
        iris = np.asarray(m_r) > 127
        return stem, "ok", {"orig_w": w, "orig_h": h, "scale": s, "new_w": nw, "new_h": nh,
                            "exif_rotation_used": rotated, "iris_px": int(iris.sum())}
    except Exception as e:                             # report the problem and carry on
        return stem, "error", repr(e)


def balanced_groups(counts, n_groups, seed=42, restarts=5000):
    """Split participants into n_groups with near-equal numbers of images (whole participants only).

    counts: {participant: number of images}. The result is the same for the same counts and seed.
    """
    rng = random.Random(seed)
    subjects = sorted(counts)
    best, best_spread = None, None
    for _ in range(restarts):
        rng.shuffle(subjects)
        groups, totals = [[] for _ in range(n_groups)], [0] * n_groups
        for s in subjects:
            k = min(range(n_groups), key=lambda j: totals[j])
            groups[k].append(s)
            totals[k] += counts[s]
        spread = max(totals) - min(totals)
        if best is None or spread < best_spread:
            best, best_spread = [sorted(g) for g in groups], spread
    return best


# --- Step A: match every mask to its raw image -----------------------------------
def match_pairs(cfg):
    """Extract the masks of both devices and match them to the raw images. Writes work/pairs.csv."""
    cfg.make_dirs()
    if os.path.exists(cfg.pairs_csv):
        print("pairs.csv already exists; skipped (delete it to redo this step).")
        return pd.read_csv(cfg.pairs_csv, dtype={"subject": str})
    sources = [("iphone", cfg.path(cfg.gt_zip), cfg.path(cfg.raw_source)),
               ("redmi", cfg.path(cfg.redmi_gt_zip), cfg.path(cfg.redmi_raw_source))]
    rows = []
    for role, gt_zip, raw in sources:
        if not os.path.exists(gt_zip):
            raise FileNotFoundError(f"[{role}] mask archive not found: {gt_zip}")
        mask_dir = os.path.join(cfg.local_dir, f"gt_native_{role}")
        stems = extract_masks(gt_zip, mask_dir)
        imgs, dups = list_images(raw, os.path.join(cfg.local_dir, f"raw_{role}"))
        print(f"[{role}] masks: {len(stems)} | raw images: {len(imgs)}")
        if dups:
            print(f"   warning: {len(dups)} image names occur more than once, e.g. {dups[:3]}")
        lower = {k.lower(): v for k, v in imgs.items()}
        missing = []
        for s in stems:
            p = imgs.get(s) or lower.get(s.lower())
            if p is None:
                missing.append(s)
                continue
            rows.append({"image": s, "role": role, "img_path": p,
                         "mask_path": os.path.join(mask_dir, s + ".png"), **parse_name(s)})
        extra = sorted(set(k.lower() for k in imgs) - set(s.lower() for s in stems))
        print(f"   masks without a raw image: {len(missing)} | raw images without a mask: {len(extra)}")
    if not rows:
        raise SystemExit("No mask could be matched to a raw image: image and mask names must match.")
    pairs = pd.DataFrame(rows)
    pairs.to_csv(cfg.pairs_csv, index=False)
    for role, name in [("iphone", "iPhone 13"), ("redmi", "Redmi 13C")]:
        d = pairs[pairs.role == role]
        print(f"{name}: {len(d)} images from {d.subject.nunique()} participants "
              f"(front camera {int((d.camera == 'F').sum())}, rear camera {int((d.camera == 'R').sum())})")
    if not (pairs.role == "redmi").any():
        raise SystemExit("No Redmi 13C image could be matched to a mask; the validation set would be empty.")
    return pairs


# --- Step B: resize and pad every image and mask ------------------------------------
def preprocess_all(cfg):
    """Resize + pad all matched pairs to input_size x input_size and pack them into one .tar on Drive."""
    cfg.make_dirs()
    if os.path.exists(cfg.pre_tar):
        print(f"{os.path.basename(cfg.pre_tar)} already exists; skipped.")
        return pd.read_csv(os.path.join(cfg.pre_local, "meta.csv")) if os.path.exists(
            os.path.join(cfg.pre_local, "meta.csv")) else None
    pairs = pd.read_csv(cfg.pairs_csv, dtype={"subject": str})
    os.makedirs(os.path.join(cfg.pre_local, "images"), exist_ok=True)
    os.makedirs(os.path.join(cfg.pre_local, "masks"), exist_ok=True)
    jobs = [(r.image, r.img_path, r.mask_path,
             os.path.join(cfg.pre_local, "images", f"{r.image}.{cfg.img_ext}"),
             os.path.join(cfg.pre_local, "masks", f"{r.image}.png"),
             cfg.input_size, cfg.save_format) for r in pairs.itertuples()]
    meta_path = os.path.join(cfg.pre_local, "meta.csv")
    meta = pd.read_csv(meta_path).set_index("image").to_dict("index") if os.path.exists(meta_path) else {}
    problems, t0 = [], time.time()
    with Pool(cfg.num_workers) as pool:
        for k, (stem, status, info) in enumerate(pool.imap_unordered(preprocess_one, jobs, chunksize=4), 1):
            if status == "ok":
                meta[stem] = info
            elif status != "skip":
                problems.append({"image": stem, "problem": status, "detail": info})
            if k % 250 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} images ({time.time() - t0:.0f} s)")
    meta_df = pd.DataFrame.from_dict(meta, orient="index").rename_axis("image").reset_index()
    meta_df.to_csv(meta_path, index=False)
    if problems:
        pd.DataFrame(problems).to_csv(os.path.join(cfg.work_dir, "preprocessing_problems.csv"), index=False)
        print(f"{len(problems)} images could not be processed (see work/preprocessing_problems.csv).")
    print(f"Preprocessed: {len(meta_df)} images.")
    with tarfile.open(cfg.pre_tar + ".tmp", "w") as tar:
        tar.add(cfg.pre_local, arcname=os.path.basename(cfg.pre_local))
    os.replace(cfg.pre_tar + ".tmp", cfg.pre_tar)
    print(f"Saved {cfg.pre_tar} ({os.path.getsize(cfg.pre_tar) / 1e9:.2f} GB)")
    return meta_df


# --- Step C: split by participant ------------------------------------------------
def make_split(cfg, force_new=False):
    """iPhone 13 participants -> training or test (about 80/20 of the images); all Redmi 13C images -> validation.

    Every image of a participant goes to the same set. The split is saved once and then reused,
    so that every model is trained and tested on the same images.
    """
    if os.path.exists(cfg.splits_csv) and not force_new:
        print(f"Using the existing split: {cfg.splits_csv}")
    else:
        if os.path.exists(cfg.splits_csv) and any(os.path.isdir(p) and os.listdir(p) for p in [cfg.ckpt, cfg.preds]):
            raise SystemExit("Models were already trained on the saved split. Move the checkpoints and preds "
                             "folders out of work/ before making a new split.")
        pairs = pd.read_csv(cfg.pairs_csv, dtype={"subject": str})
        done = set(pd.read_csv(os.path.join(cfg.pre_local, "meta.csv")).image)
        df = pairs[pairs.image.isin(done)].copy()
        df["subject_key"] = df.device + "_" + df.subject
        counts = df[df.role == "iphone"].subject_key.value_counts().to_dict()
        test_subj = set(balanced_groups(counts, round(1 / cfg.test_fraction), seed=cfg.seed)[0])
        df["set"] = np.where(df.role == "redmi", "val",
                             np.where(df.subject_key.isin(test_subj), "test", "train"))
        cols = ["image", "role", "device", "subject", "subject_key", "eye", "camera", "set"]
        df[cols].to_csv(cfg.splits_csv, index=False)
        print(f"Saved a new split: {cfg.splits_csv}")
    splits = pd.read_csv(cfg.splits_csv, dtype={"subject": str})
    assert (splits.groupby("subject_key")["set"].nunique() == 1).all(), "A participant appears in more than one set!"
    summary = splits.groupby("set").agg(images=("image", "size"), participants=("subject_key", "nunique"))
    print(summary.reindex([s for s in ["train", "val", "test"] if s in summary.index]))
    print("Check passed: every participant is in exactly one set.")
    return splits


# --- Every session: copy the data to the local disk and load the split --------------
def copy_to_local(cfg):
    if not os.path.exists(os.path.join(cfg.pre_local, "meta.csv")):
        print("Copying the preprocessed data from Drive to the local disk ...")
        os.makedirs(cfg.local_dir, exist_ok=True)
        with tarfile.open(cfg.pre_tar) as tar:
            try:
                tar.extractall(cfg.local_dir, filter="data")
            except TypeError:                          # older Python without the filter argument
                tar.extractall(cfg.local_dir)


def load_split(cfg):
    """Return the split table and the lists of training, validation and test images."""
    splits = pd.read_csv(cfg.splits_csv, dtype={"subject": str})
    train = splits[splits.set == "train"].image.tolist()
    val = splits[splits.set == "val"].image.tolist()
    test = splits[splits.set == "test"].image.tolist()
    print(f"train {len(train)} | validation {len(val)} | test {len(test)} images")
    return splits, train, val, test

"""All settings for the MIREIS benchmark in one place.

Create a Config in each notebook and change only what differs on your machine, e.g.

    cfg = Config(data_root="/content/drive/MyDrive/MIREIS")

Every other setting keeps the value used in the experiments.
"""
import os
from dataclasses import dataclass


@dataclass
class Config:
    # --- Where the data are -------------------------------------------------
    data_root: str = "/content/drive/MyDrive/MIREIS"   # folder with the files below
    gt_zip: str = "Archive.zip"                  # CVAT export (Pascal VOC) with the iPhone 13 masks
    raw_source: str = "raw_iphone13.zip"         # raw iPhone 13 images (.zip or folder)
    redmi_gt_zip: str = "Archive_redmi13c.zip"   # CVAT export with the Redmi 13C masks
    redmi_raw_source: str = "raw_redmi13c.zip"   # raw Redmi 13C images (.zip or folder)
    work_dir: str = ""                           # everything the code creates; default: <data_root>/work
    local_dir: str = "/content/mireis"           # fast local disk (cleared when the Colab runtime resets)

    # --- Preprocessing and split --------------------------------------------
    input_size: int = 1024        # longer side resized to this, then zero-padded to a square
    save_format: str = "jpg"      # "jpg" (quality 95) or "png" (lossless, larger)
    seed: int = 42
    test_fraction: float = 0.20   # share of iPhone 13 participants in the test set

    # --- Training (the same for every model) --------------------------------
    max_epochs: int = 1000
    stop_miou: float = 0.0        # no absolute threshold: stop when the validation mIoU ...
    patience: int = 20            # ... has not improved for this many consecutive epochs
    lr: float = 1e-4
    lr_factor: float = 0.5        # ReduceLROnPlateau on the validation loss
    lr_patience: int = 5
    loss: str = "bce_dice"        # "bce_dice" (BCE + soft Dice) or "bce"
    unet_batch: int = 4           # use 2 on a GPU with less memory (L4 or T4)
    num_workers: int = min(8, os.cpu_count() or 1)

    # --- Original SAM baseline -----------------------------------------------
    sam_type: str = "vit_b"                 # "vit_b", "vit_l" or "vit_h"
    sam_mode: str = "finetune_decoder"      # "finetune_decoder" or "zero_shot"
    sam_batch: int = 8
    emb_batch: int = 2                      # batch size when computing SAM image embeddings
    box_jitter_px: int = 20                 # random shift of the box prompt, training only

    # --- Metrics and efficiency ----------------------------------------------
    miou_mode: str = "iris"       # "iris": IoU of the iris class; "two_class": mean of iris and background IoU
    fps_images: int = 100         # timed images (batch size 1) after 10 warm-up images
    fps_precision: str = "fp32"   # keep the same for every model
    save_preds: bool = True       # save the predicted test masks as PNG

    def __post_init__(self):
        if not self.work_dir:
            self.work_dir = os.path.join(self.data_root, "work")

    def path(self, name):
        """Full path of a file given relative to data_root (absolute paths are kept)."""
        return name if os.path.isabs(name) else os.path.join(self.data_root, name)

    # --- Derived paths ---------------------------------------------------------
    @property
    def img_ext(self):
        return "jpg" if self.save_format == "jpg" else "png"

    @property
    def pre_local(self):          # preprocessed images and masks on the local disk
        return os.path.join(self.local_dir, f"pre{self.input_size}")

    @property
    def pre_tar(self):            # the same, packed into one file on Drive
        return os.path.join(self.work_dir, f"pre{self.input_size}.tar")

    @property
    def pairs_csv(self):
        return os.path.join(self.work_dir, "pairs.csv")

    @property
    def splits_csv(self):
        return os.path.join(self.work_dir, "splits.csv")

    @property
    def results(self):
        return os.path.join(self.work_dir, "results")

    @property
    def ckpt(self):
        return os.path.join(self.work_dir, "checkpoints")

    @property
    def preds(self):
        return os.path.join(self.work_dir, "preds")

    def make_dirs(self):
        for d in [self.work_dir, self.local_dir, self.results, self.ckpt]:
            os.makedirs(d, exist_ok=True)

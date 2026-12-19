"""Training, testing and efficiency measurement shared by all models."""
import os
import time
import random
import hashlib

import numpy as np
import pandas as pd
from PIL import Image
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torch.utils.flop_counter import FlopCounterMode

from .metrics import score_pair

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_NAME = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
torch.backends.cudnn.benchmark = True


def seed_everything(seed=42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class SegDataset(Dataset):
    """Returns the preprocessed image (3 x H x W, 0-255, float), its binary mask (1 x H x W) and its name."""

    def __init__(self, cfg, stems):
        self.cfg, self.stems = cfg, list(stems)

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        s = self.stems[i]
        img = np.asarray(Image.open(os.path.join(self.cfg.pre_local, "images", f"{s}.{self.cfg.img_ext}"))
                         .convert("RGB"), dtype=np.uint8)
        m = np.asarray(Image.open(os.path.join(self.cfg.pre_local, "masks", f"{s}.png"))) > 127
        return (torch.from_numpy(img.copy()).permute(2, 0, 1).float(),
                torch.from_numpy(m.astype(np.float32))[None], s)


def make_loader(cfg, dataset, batch, shuffle):
    g = torch.Generator()
    g.manual_seed(cfg.seed)
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle, num_workers=cfg.num_workers,
                      pin_memory=torch.cuda.is_available(), generator=g)


def split_id(train, val):
    """Fingerprint of the training and validation images, stored in every checkpoint."""
    return hashlib.md5("|".join(sorted(train) + ["#"] + sorted(val)).encode()).hexdigest()


class StopRule:
    """Stop after max_epochs, or once the validation mIoU has exceeded stop_miou and has then
    not improved for `patience` consecutive epochs."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.best, self.best_epoch, self.wait = -1.0, -1, 0

    def update(self, miou, epoch):
        improved = miou > self.best
        if improved:
            self.best, self.best_epoch, self.wait = miou, epoch, 0
        else:
            self.wait += 1
        stop = (self.best > self.cfg.stop_miou and self.wait >= self.cfg.patience) or epoch + 1 >= self.cfg.max_epochs
        return improved, stop

    def state(self):
        return {"best": self.best, "best_epoch": self.best_epoch, "wait": self.wait}

    def load(self, d):
        self.best, self.best_epoch, self.wait = d["best"], d["best_epoch"], d["wait"]


class BCEDiceLoss(nn.Module):
    """BCE + soft Dice. The Dice term is computed per image on the predicted probabilities, so the
    small iris region (well under 1% of the pixels) weighs as much as the background."""

    def __init__(self, smooth=1.0):
        super().__init__()
        self.bce, self.smooth = nn.BCEWithLogitsLoss(), smooth

    def forward(self, logits, y):
        p, t = torch.sigmoid(logits).flatten(1), y.flatten(1)
        dice = (2 * (p * t).sum(1) + self.smooth) / (p.sum(1) + t.sum(1) + self.smooth)
        return self.bce(logits, y) + (1 - dice).mean()


def make_loss(kind):
    return BCEDiceLoss() if kind == "bce_dice" else nn.BCEWithLogitsLoss()


def save_ckpt(path, **state):
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)               # never leaves a half-written checkpoint


@torch.no_grad()
def validate(logits_fn, loader, loss_fn, miou_mode="iris"):
    """Mean loss and mean per-image IoU (in %) over a loader."""
    total, n, scores = 0.0, 0, []
    for batch in loader:
        logits, y = logits_fn(batch)
        total += loss_fn(logits.float(), y).item() * y.shape[0]
        n += y.shape[0]
        p, g = (logits >= 0).flatten(1), (y > 0.5).flatten(1)
        iou = (p & g).sum(1) / (p | g).sum(1).clamp(min=1)
        if miou_mode == "two_class":
            iou = (iou + (~p & ~g).sum(1) / (~p | ~g).sum(1).clamp(min=1)) / 2
        scores.append(iou.float().cpu())
    return total / n, 100 * torch.cat(scores).mean().item()


def fit(cfg, name, module, train_logits, val_logits, train_loader, val_loader, train_ids, val_ids, use_amp=True):
    """Train `module` with Adam and ReduceLROnPlateau until the stopping rule ends training.

    train_logits / val_logits map a batch to (logits, targets). Saves checkpoints/<name>/last.pt after
    every epoch and best.pt at the highest validation mIoU; after a disconnect it resumes from last.pt.
    """
    use_amp = use_amp and torch.cuda.is_available()
    ckdir = os.path.join(cfg.ckpt, name)
    os.makedirs(ckdir, exist_ok=True)
    last, best_path = os.path.join(ckdir, "last.pt"), os.path.join(ckdir, "best.pt")
    params = [p for p in module.parameters() if p.requires_grad]
    opt = torch.optim.Adam(params, lr=cfg.lr)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, mode="min", factor=cfg.lr_factor,
                                                       patience=cfg.lr_patience)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = make_loss(cfg.loss)
    rule, start, history = StopRule(cfg), 0, []
    sid = split_id(train_ids, val_ids)
    if os.path.exists(last):
        ck = torch.load(last, map_location=DEVICE, weights_only=False)
        if ck.get("split_id") != sid:
            raise SystemExit(f"{name}: the checkpoint in {ckdir} was trained on a different split. "
                             "Move or delete that folder and run again.")
        module.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        scaler.load_state_dict(ck["scaler"])
        rule.load(ck["rule"])
        start, history = ck["epoch"] + 1, ck["history"]
        if ck["finished"]:
            print(f"{name}: training already finished after {ck['epoch'] + 1} epochs "
                  f"(best validation mIoU {rule.best:.2f} at epoch {rule.best_epoch + 1}).")
            return
        print(f"{name}: resuming at epoch {start + 1}")
    for epoch in range(start, cfg.max_epochs):
        t0 = time.time()
        module.train()
        total, n = 0.0, 0
        for batch in train_loader:
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                logits, y = train_logits(batch)
                loss = loss_fn(logits.float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            total += loss.item() * y.shape[0]
            n += y.shape[0]
        module.eval()
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            val_loss, val_miou = validate(val_logits, val_loader, loss_fn, cfg.miou_mode)
        sched.step(val_loss)
        improved, stop = rule.update(val_miou, epoch)
        if improved:
            save_ckpt(best_path, model=module.state_dict(), epoch=epoch, val_miou=val_miou, split_id=sid,
                      loss=cfg.loss)
        secs = time.time() - t0
        history.append({"epoch": epoch + 1, "train_loss": total / n, "val_loss": val_loss, "val_miou": val_miou,
                        "lr": opt.param_groups[0]["lr"], "seconds": secs})
        save_ckpt(last, model=module.state_dict(), opt=opt.state_dict(), sched=sched.state_dict(),
                  scaler=scaler.state_dict(), rule=rule.state(), epoch=epoch, history=history, finished=stop,
                  split_id=sid, loss=cfg.loss)
        pd.DataFrame(history).to_csv(os.path.join(ckdir, "history.csv"), index=False)
        print(f"{name} | epoch {epoch + 1:4d} | train loss {total / n:.4f} | val loss {val_loss:.4f} | "
              f"val mIoU {val_miou:6.2f} | best {rule.best:6.2f} (epoch {rule.best_epoch + 1}) | {secs:4.0f} s"
              + ("  *saved best" if improved else ""))
        if stop:
            print(f"{name}: stopped after {epoch + 1} epochs; best validation mIoU {rule.best:.2f} "
                  f"at epoch {rule.best_epoch + 1}.")
            break


def load_best(cfg, name, module, train_ids, val_ids):
    """Load checkpoints/<name>/best.pt, refusing a checkpoint trained on a different split."""
    ck = torch.load(os.path.join(cfg.ckpt, name, "best.pt"), map_location=DEVICE, weights_only=False)
    if ck.get("split_id") != split_id(train_ids, val_ids):
        raise SystemExit(f"{name}: best.pt was trained on a different split; train the model again.")
    module.load_state_dict(ck["model"])
    print(f"{name}: loaded best.pt (epoch {ck['epoch'] + 1}, validation mIoU {ck['val_miou']:.2f})")


@torch.no_grad()
def evaluate_test(cfg, name, logits_fn, loader, splits):
    """Score every test image -> results/per_image_<name>.csv (and the predicted masks as PNG)."""
    out_dir = os.path.join(cfg.preds, name)
    if cfg.save_preds:
        os.makedirs(out_dir, exist_ok=True)
    rows = []
    for batch in loader:
        logits, y = logits_fn(batch)
        preds = (logits >= 0).squeeze(1).cpu().numpy()
        gts = (y > 0.5).squeeze(1).cpu().numpy()
        for s, p, g in zip(batch[-1], preds, gts):
            rows.append({"model": name, "image": s, **score_pair(p, g, cfg.miou_mode)})
            if cfg.save_preds:
                Image.fromarray(p.astype(np.uint8) * 255).save(os.path.join(out_dir, f"{s}.png"))
    df = pd.DataFrame(rows)
    for c in ["miou", "dice", "precision", "recall"]:
        df[c] = 100 * df[c]
    df = df.merge(splits[["image", "subject", "camera", "eye"]], on="image", how="left")
    os.makedirs(cfg.results, exist_ok=True)
    path = os.path.join(cfg.results, f"per_image_{name}.csv")
    df.to_csv(path, index=False)
    print(f"{name}: {len(df)} test images scored -> {path}")
    print(df[["miou", "dice", "precision", "recall", "hd"]].agg(["mean", "std"]).round(2))
    if df.hd.isna().any():
        print(f"   {int(df.hd.isna().sum())} images have no Hausdorff distance (empty prediction).")
    return df


# --- Efficiency -----------------------------------------------------------------------
def count_params(module):
    return (sum(p.numel() for p in module.parameters()),
            sum(p.numel() for p in module.parameters() if p.requires_grad))


@torch.no_grad()
def count_flops(fn, *args):
    """FLOPs for one forward pass (2 FLOPs per multiply-add; GMACs = GFLOPs / 2)."""
    with FlopCounterMode(display=False) as fc:
        fn(*args)
    return fc.get_total_flops()


@torch.no_grad()
def measure_fps(cfg, fn, inputs, warmup=10):
    """Images per second and milliseconds per image at batch size 1."""
    with torch.autocast("cuda", dtype=torch.float16, enabled=(cfg.fps_precision == "fp16"
                                                             and torch.cuda.is_available())):
        for i in range(warmup):
            fn(*inputs[i % len(inputs)])
        _sync()
        t0 = time.perf_counter()
        for i in range(cfg.fps_images):
            fn(*inputs[i % len(inputs)])
        _sync()
        dt = time.perf_counter() - t0
    return cfg.fps_images / dt, 1000 * dt / cfg.fps_images


def save_efficiency(cfg, name, params_total, params_trainable, flops, fps, ms):
    """Add or replace the row of `name` in results/efficiency.csv."""
    row = {"model": name, "gpu": GPU_NAME, "precision": cfg.fps_precision,
           "input": f"{cfg.input_size}x{cfg.input_size}", "batch": 1, "params_total": params_total,
           "params_trainable": params_trainable, "gflops": flops / 1e9, "gmacs": flops / 2e9,
           "fps": fps, "ms_per_image": ms}
    os.makedirs(cfg.results, exist_ok=True)
    path = os.path.join(cfg.results, "efficiency.csv")
    df = pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()
    df = pd.concat([df[df.model != name] if len(df) else df, pd.DataFrame([row])], ignore_index=True)
    df.to_csv(path, index=False)
    print(pd.DataFrame([row]).T.rename(columns={0: name}))

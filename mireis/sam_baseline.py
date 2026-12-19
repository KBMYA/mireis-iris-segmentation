"""Original SAM baseline: frozen image and prompt encoders, mask decoder fine-tuned (or zero-shot).

The prompt is the bounding box of the ground-truth iris, which simulates a manual box prompt.
Image embeddings are computed once and cached, so that fine-tuning the decoder is fast.
"""
import os
import time
import urllib.request

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from .training import DEVICE, SegDataset, make_loader

SAM_URLS = {"vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth",
            "vit_l": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
            "vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"}


def mask_box(m, size, jitter=0):
    """Bounding box [x0, y0, x1, y1] of the iris in a binary mask; the whole image if the mask is empty."""
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return np.array([0, 0, size - 1, size - 1], np.float32)
    b = np.array([xs.min(), ys.min(), xs.max(), ys.max()], np.float32)
    if jitter:
        b += torch.randint(-jitter, jitter + 1, (4,)).numpy()
        b = np.clip(b, 0, size - 1)
        b[2], b[3] = max(b[2], b[0] + 1), max(b[3], b[1] + 1)
    return b


class SAMBaseline:
    def __init__(self, cfg, checkpoint=None):
        """Load the pretrained SAM (downloaded once into work/checkpoints/) and freeze its encoders.

        checkpoint: path to a .pth file; None downloads the official weights for cfg.sam_type.
        """
        from segment_anything import sam_model_registry
        self.cfg = cfg
        if checkpoint is None:
            checkpoint = os.path.join(cfg.ckpt, os.path.basename(SAM_URLS[cfg.sam_type]))
            if not os.path.exists(checkpoint):
                print("Downloading the SAM checkpoint ...")
                os.makedirs(cfg.ckpt, exist_ok=True)
                urllib.request.urlretrieve(SAM_URLS[cfg.sam_type], checkpoint)
        self.sam = sam_model_registry[cfg.sam_type](checkpoint=checkpoint).to(DEVICE).eval()
        for p in self.sam.image_encoder.parameters():
            p.requires_grad_(False)
        for p in self.sam.prompt_encoder.parameters():
            p.requires_grad_(False)
        self.emb_dir = os.path.join(cfg.local_dir, f"sam_emb_{cfg.sam_type}")
        os.makedirs(self.emb_dir, exist_ok=True)

    @torch.no_grad()
    def cache_embeddings(self, stems):
        """Compute the image-encoder output of every image once and save it as .npy (float16)."""
        todo = [s for s in stems if not os.path.exists(os.path.join(self.emb_dir, f"{s}.npy"))]
        print(f"Computing {len(todo)} SAM image embeddings ({len(stems) - len(todo)} already cached) ...")
        if not todo:
            return
        t0, done = time.time(), 0
        loader = make_loader(self.cfg, SegDataset(self.cfg, todo), self.cfg.emb_batch, shuffle=False)
        for x, _, names in loader:
            emb = self.sam.image_encoder(self.sam.preprocess(x.to(DEVICE)))      # (B, 256, 64, 64)
            for e, s in zip(emb.half().cpu().numpy(), names):
                np.save(os.path.join(self.emb_dir, f"{s}.npy"), e)
            done += len(names)
            if done % 500 < self.cfg.emb_batch:
                print(f"  {done}/{len(todo)} ({time.time() - t0:.0f} s)")

    def decode(self, emb, boxes):
        """Prompt encoder + mask decoder, one image at a time (the decoder expects one image per call)."""
        pe = self.sam.prompt_encoder.get_dense_pe()
        outs = []
        for i in range(emb.shape[0]):
            with torch.no_grad():
                sparse, dense = self.sam.prompt_encoder(points=None, boxes=boxes[i:i + 1], masks=None)
            low, _ = self.sam.mask_decoder(image_embeddings=emb[i:i + 1], image_pe=pe,
                                           sparse_prompt_embeddings=sparse, dense_prompt_embeddings=dense,
                                           multimask_output=False)
            outs.append(low)
        size = self.cfg.input_size
        return F.interpolate(torch.cat(outs), (size, size), mode="bilinear", align_corners=False)

    def logits(self, batch):
        """(cached embedding, mask, box, name) batch -> (logits, targets)."""
        emb, y, box = (t.to(DEVICE, non_blocking=True) for t in batch[:3])
        return self.decode(emb, box), y

    def full(self, x, box):
        """The whole pipeline for one image (normalization, image encoder, prompt encoder, mask decoder),
        used to count FLOPs and measure speed."""
        return self.decode(self.sam.image_encoder(self.sam.preprocess(x)), box)


class EmbDataset(Dataset):
    """Cached SAM embedding, binary mask, box prompt and name of each image."""

    def __init__(self, cfg, emb_dir, stems, jitter=0):
        self.cfg, self.emb_dir, self.stems, self.jitter = cfg, emb_dir, list(stems), jitter

    def __len__(self):
        return len(self.stems)

    def __getitem__(self, i):
        s = self.stems[i]
        emb = torch.from_numpy(np.load(os.path.join(self.emb_dir, f"{s}.npy")).astype(np.float32))
        m = np.asarray(Image.open(os.path.join(self.cfg.pre_local, "masks", f"{s}.png"))) > 127
        box = mask_box(m, self.cfg.input_size, self.jitter)
        return emb, torch.from_numpy(m.astype(np.float32))[None], torch.from_numpy(box), s

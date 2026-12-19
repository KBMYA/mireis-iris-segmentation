# MIREIS benchmark: iris segmentation on mobile RGB images

Code for preparing the **MIREIS** dataset (Mobile Iris-Eye Computer Vision) and for training and testing two
baseline segmentation models on it, **U-Net** and the **original Segment Anything Model (SAM)**, with a
participant-level analysis of the test results.

MIREIS contains iris images taken with two smartphones by Malaysian participants under ethics approval from
Universiti Teknologi Malaysia: 4,445 images from 62 participants with an iPhone 13 (training and test) and 452
images from 9 participants with a Redmi 13C (validation).

> **Status.** The dataset and the paper that describes it are in preparation. The dataset will be released for
> research use with the paper, and the code for our proposed model will be added here at the same time.
> This repository contains no images.

## What the code does

1. **Prepares the data.** Matches each ground-truth mask (CVAT export) to its raw image, resizes the longer side
   to 1024 pixels and zero-pads to 1024 × 1024, without cropping.
2. **Splits by participant.** All images of a participant are in the same set: the iPhone 13 participants are
   divided into training and test (about 80/20 of the images), and all Redmi 13C images form the validation set,
   so validation also checks a second device.
3. **Trains and tests the baselines** with the same loss (BCE + soft Dice), optimizer and stopping rule:
   * **U-Net** (about 31 million parameters), trained from scratch;
   * **Original SAM** (ViT-B) with a box prompt taken from the ground truth (a simulated manual prompt);
     the image and prompt encoders are frozen and the mask decoder is fine-tuned.
4. **Scores every test image** (IoU, Dice, precision, recall, Hausdorff distance) and measures parameters,
   FLOPs and inference speed on the same GPU.
5. **Analyses the results by participant.** The test participants are split into three groups, and the
   notebook tests whether the scores depend on the group, both over the images and with each participant
   counted once (ANOVA on participant means, a linear mixed model with a random intercept per participant,
   and the intraclass correlation).

## Repository structure

```
mireis/                       Python package used by the notebooks
  config.py                   all settings in one place
  data.py                     mask extraction, resize and pad, split by participant
  metrics.py                  per-image IoU, Dice, precision, recall, Hausdorff distance
  training.py                 training loop with checkpoints, testing, FLOPs and speed
  unet.py                     U-Net
  sam_baseline.py             original SAM with a box prompt
  analysis.py                 combined results and participant-level analysis
notebooks/
  01_prepare_data.ipynb       run once
  02_unet.ipynb
  03_sam_baseline.ipynb
  04_results_and_participant_analysis.ipynb
```

## How to run (Google Colab)

1. Put the MIREIS files in a Google Drive folder, by default `MyDrive/MIREIS/`:

   | File | Contents |
   |---|---|
   | `Archive.zip` | iPhone 13 ground-truth masks (CVAT export, Pascal VOC format) |
   | `raw_iphone13.zip` | raw iPhone 13 images, named like their masks (e.g. `IP13_001_L_F_0100.jpg`) |
   | `Archive_redmi13c.zip` | Redmi 13C ground-truth masks |
   | `raw_redmi13c.zip` | raw Redmi 13C images |

   Image names follow `DEVICE_PARTICIPANT_EYE_CAMERA_NUMBER` (eye L or R; camera F for front or R for rear).
2. Open the notebooks in Colab in order. If your data folder is not `MyDrive/MIREIS/`, change
   `Config(data_root=...)` in the first cell. Notebooks 02 and 03 need a GPU.

   | Notebook | Open in Colab |
   |---|---|
   | 1. Prepare the data | [01_prepare_data.ipynb](https://colab.research.google.com/github/KBMYA/mireis-iris-segmentation/blob/main/notebooks/01_prepare_data.ipynb) |
   | 2. U-Net | [02_unet.ipynb](https://colab.research.google.com/github/KBMYA/mireis-iris-segmentation/blob/main/notebooks/02_unet.ipynb) |
   | 3. Original SAM | [03_sam_baseline.ipynb](https://colab.research.google.com/github/KBMYA/mireis-iris-segmentation/blob/main/notebooks/03_sam_baseline.ipynb) |
   | 4. Results and participant-level analysis | [04_results_and_participant_analysis.ipynb](https://colab.research.google.com/github/KBMYA/mireis-iris-segmentation/blob/main/notebooks/04_results_and_participant_analysis.ipynb) |
3. Everything the code creates goes into `work/` inside the data folder: the preprocessed data, the split,
   checkpoints, predicted masks and results. Training saves a checkpoint after every epoch and resumes
   after a disconnect.

The settings used in the experiments are the defaults in `mireis/config.py`.

## Outputs

| File (in `work/`) | Contents |
|---|---|
| `splits.csv` | set (train, val or test) of every image |
| `checkpoints/<model>/history.csv` | loss and validation IoU per epoch |
| `results/per_image_<model>.csv`, `results/per_image_scores.csv` | scores for every test image |
| `results/efficiency.csv` | parameters, GFLOPs, FPS and ms per image, with the GPU used |
| `results/participant_level.csv` | ANOVA, mixed-model and ICC results for each model and metric |
| `preds/<model>/*.png` | predicted test masks |

## Software

Experiments were run on Google Colab with an NVIDIA A100 GPU, Python 3.13, PyTorch 2.11, NumPy 2.1,
SciPy 1.16, pandas 2.2 and Pillow 11.3. The packages are listed in `requirements.txt`.

## Privacy

The images show participants' eyes, which are biometric data. They are not included in this repository,
and notebook outputs must be cleared before notebooks are saved here.

## Citation

The paper is in preparation; the citation will be added here when it is published.

## Licence

The code is released under the MIT Licence (see `LICENSE`). The MIREIS dataset will have its own terms of use.

## Contact

Nurul Amirah Mashudi, amirahmashudi@gmail.com

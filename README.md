# Anime Line-Art Colorization with Color Classification

A PyTorch notebook (made for Google Colab) that turns a black-and-white **line drawing** into a **colored image**. Instead of regressing RGB values directly, the network **classifies every pixel into one of 512 colors** from a learned palette, following the architecture figure given in the course project (a CNN with a "Probability Prediction" layer, followed by a multiplication with the line drawing).

**Notebook:** `colorization_anime_paper_net.ipynb`

---

## Table of contents

1. [Overview](#overview)
2. [Results](#results)
3. [Architecture](#architecture)
4. [How to run](#how-to-run)
5. [Quick inference on a random image](#quick-inference-on-a-random-image)
6. [Step-by-step code walkthrough](#step-by-step-code-walkthrough)
7. [Limitations and notes](#limitations-and-notes)
8. [Dataset and credits](#dataset-and-credits)

---

## Overview

**Big picture:** the input is a black-and-white image (lines only) and the output is the same image in color. For every pixel, the network picks one of 512 colors from a "palette" (color classification).

The pipeline:

1. Prepare the dataset (pairs of line drawing and colored image).
2. Build a 512-color palette and assign each colored pixel to its nearest palette color (the *label*).
3. Train the network to guess the color label of each pixel from the line drawing alone.
4. Convert the output probabilities into a colored image and multiply it by the line drawing.

**Why classification instead of regression?** A character's hair could plausibly be blue, brown or red. A regression loss (L1/MSE) averages all plausible answers and produces dull, brownish-gray colors. Classification keeps a *distribution* over colors, so the output can be much more vivid.

---

## Results

30 epochs, about 265 seconds per epoch on a Colab GPU (about 2.2 hours in total).

| Split | Loss | Pixel accuracy | RGB L1 | L1 floor (palette limit) |
|---|---|---|---|---|
| Validation | 4.8206 | 0.4175 | 0.0838 | 0.0128 |
| Test | 4.8427 | 0.4184 | 0.0841 | 0.0131 |

- *Pixel accuracy* is measured on the 64x64 output grid: the fraction of pixels whose palette color is predicted exactly (512 classes).
- *L1 floor* is the error you would get by painting the ground-truth image with the 512-color palette. No model using this palette can do better than that.
- Validation and test numbers are almost identical, so picking the best epoch with the validation set did not inflate the test result.
- The validation loss curve is noisy during training (it jumps between about 4.8 and 6.2) while the training curve is smooth. It stabilizes as the cosine learning-rate schedule decays. The cause was not investigated; one hypothesis is BatchNorm statistics in evaluation mode combined with a high learning rate.

Typical failure: the overall color of a character (for example hair color) is often wrong, because a line drawing alone does not say what color the hair is.

### Visual Results

![Selected test samples](test_samples_paper_kmeans_K512_nall%20%281%29.png)

### Pretrained Model

The trained model weights are available in the [v1.0.0 GitHub Release](https://github.com/MdDadkhah-ship-it/anime-line-art-colorizatio/releases/tag/v1.0.0).

**Download:** `best_paper_kmeans_K512_nall.pth`

The pretrained weights can be used for inference without retraining the model.

---

## Architecture

The network follows the architecture figure from the project description. There are **no skip connections**; the only "skip" is the final multiplication with the line drawing.

| Layer | Input -> output channels | Spatial size |
|---|---|---|
| `f1` | 1 -> 64 | 256x256 |
| `f2` (stride 2) | 64 -> 128 | 128x128 |
| `f3` (stride 2) | 128 -> 256 | 64x64 |
| `f4` (stride 2) | 256 -> 512 | 32x32 |
| `f5`, `f6`, `f7` | 512 -> 512 | 32x32 |
| `up` (transposed conv) | 512 -> 256 | 64x64 |
| `prob` (conv 3x3) | 256 -> K (=512) | 64x64 |

Each block `f1`...`f7` is `Conv2d -> BatchNorm -> ReLU`.

Mapping to the figure:

| Figure | Code |
|---|---|
| Line Drawing 1x256x256 | input: dark sketch on a white background |
| 64@256, 128@128, 256@64, four 512@32 boxes | `f1` ... `f7` |
| 256@64 | `up` |
| **Probability Prediction 512@64** | `prob`: 512 color-class scores per pixel |
| Color Prediction 3x256x256 | `decode()` (annealed mean in Lab + 4x upsampling) |
| multiplication and Final Result | `compose()` |

**Interpretation notes** (these are my reading of the figure, not facts from the source):

- The number 512 under "Probability Prediction" is interpreted as the **number of color classes**. This matches 8x8x8 = 512 (8 levels per RGB channel). The notebook supports a learned k-means palette (`PALETTE_MODE="kmeans"`, default) and a fixed 8x8x8 grid (`"grid"`).
- Prediction happens at 64x64 (a quarter of the resolution), like the figure.
- Because the output is a probability distribution, the multiplication by the line drawing is applied **after** decoding the color, not inside the loss.

Data flow:

```
line (1x256x256) -> network -> 512 scores per pixel at 64x64
  -> softmax with temperature -> weighted average of palette colors (Lab)
  -> upsample to 256x256 -> convert to RGB -> multiply by the line drawing
  -> final colored image
```

---

## How to run

1. Open `colorization_anime_paper_net.ipynb` in Google Colab and select a **GPU** runtime (Runtime -> Change runtime type).
2. Run the cells from top to bottom. The notebook will:
   - mount Google Drive,
   - download the dataset from Kaggle (via `kagglehub`) or restore it from Drive if it was saved earlier,
   - build the cache, the palette and the labels,
   - train the model and save everything to Drive.
3. If `kagglehub` asks for authentication, set `KAGGLE_USERNAME` and `KAGGLE_KEY` with `os.environ`, or download the dataset manually and point `ROOT` to its folder.

**Two run modes:**

- `TRAIN = True`: build the dataset if needed, train, then evaluate.
- `TRAIN = False`: only load the dataset and weights from Drive and run validation/test (no Kaggle, no training).

**Files saved to Drive** (folder `PROJECT`, every name ends with a `TAG` such as `paper_kmeans_K512_nall`):

| File | Content |
|---|---|
| `anime_cache_TAG.tar` | processed dataset (colored images, line drawings, labels; train/val/test) |
| `palette_lab_TAG.npy`, `class_counts_TAG.npy` | color palette and class frequencies |
| `best_TAG.pth` | weights of the best epoch (lowest validation loss) |
| `final_TAG.pth` | weights of the last epoch |
| `last_state_TAG.pt` | full training state, used to resume after a disconnect |
| `run_info_TAG.json`, `eval_results_TAG.json`, `test_samples_TAG.png` | training history, validation/test metrics and sample figures |

**Resuming:** if Colab disconnects or the free GPU quota ends, re-run the cells. With `RESUME=True` training continues from the last finished epoch. Do not change `EPOCHS` in the middle of a run, because the cosine scheduler depends on it.

**Main settings:**

| Setting | Meaning |
|---|---|
| `K = 512` | number of palette colors (classes) |
| `PALETTE_MODE` | `"kmeans"` (learned) or `"grid"` (fixed 8x8x8) |
| `USE_DILATION` | `True` uses dilated convolutions in the 32x32 blocks (larger receptive field) |
| `BATCH_SIZE = 32` | lower it to 16 if the GPU runs out of memory |
| `EPOCHS = 30`, `LR = 2e-4` | training length and learning rate |
| `WEIGHT_LAMBDA = 0.5` | strength of the rare-color class weighting |
| `N_TRAIN` | set e.g. `2000` for a quick experiment; `None` uses all data |
| `TEMP = 0.4` | softmax temperature when decoding (lower = sharper but patchier colors) |
| `LINE_MIX = 1.0` | strength of the final multiplication with the line drawing |

---

## Quick inference on a random image

Run this in a new cell after the model, helper functions and `colorize_file` have been defined (or run the notebook with `TRAIN=False` up to that point):

```python
import glob, random

# None: pick a random image from the test set
# or give a folder path, e.g. "/content/drive/MyDrive/my_sketches"
IMAGE_FOLDER = None

# load the trained weights from Drive
model = PaperNet(K, USE_DILATION).to(device)
model.load_state_dict(torch.load(CKPT_BEST, map_location=device))   # or CKPT_FINAL
model.eval()

if IMAGE_FOLDER:
    paths = []
    for ext in ("png", "jpg", "jpeg", "webp"):
        paths += glob.glob(f"{IMAGE_FOLDER}/*.{ext}")
    assert paths, "no image found in this folder"
    path = random.choice(paths)
    print("image:", path)
    colorize_file(path)
else:
    f = random.choice(test_ds.files)
    path = f"{test_ds.dir}/line/{f}"
    print("image:", path)
    colorize_file(path)
    plt.imshow(Image.open(f"{test_ds.dir}/color/{f}"))     # ground truth for comparison
    plt.title("Ground truth"); plt.axis("off"); plt.show()
```

You can change how the result looks without retraining: `colorize_file(path, temp=0.3, mix=0.8)`. Lower `temp` gives sharper colors; lower `mix` weakens the effect of the line multiplication.

---

## Step-by-step code walkthrough

### 1) Install and import libraries

```python
!pip -q install kagglehub scikit-learn scipy
```

The `!` runs the line as a system command and `-q` makes it quiet. It installs `kagglehub` (downloading from Kaggle), `scikit-learn` (k-means) and `scipy` (fast nearest-neighbor search for colors).

Imports:

- `os`: files and folders. `glob`: find files by pattern (like `*.png`). `shutil`: copy and delete folders. `subprocess`: run the `tar` command. `json`: save results. `time` and `random`: timing and randomness.
- `numpy as np`: arrays and numerical computation.
- `cv2` (OpenCV): read, resize and convert the color space of images.
- `torch`: PyTorch, the main deep learning library.
- `torch.nn as nn`: layers and losses. `torch.nn.functional as F`: ready-made functions such as resizing.
- `torchvision.transforms`: image transforms. `Dataset` and `DataLoader`: build data and group it into batches.
- `ThreadPoolExecutor`: run several jobs in parallel. `PIL.Image`: read images. `matplotlib`: plots. `tqdm`: progress bars.
- `cKDTree`: fast nearest-point search. `MiniBatchKMeans`: clustering.

```python
from google.colab import drive
drive.mount("/content/drive")
```

Connects Google Drive to Colab (you must grant permission). Afterwards Drive is available under `/content/drive`.

### 2) Configuration

```python
PROJECT = ".../anime_paper"
os.makedirs(PROJECT, exist_ok=True)
```

The folder for persistent outputs on Drive. `exist_ok=True` means "do not raise an error if it already exists".

**Network structure:**

- `IMG = 256`: image size (256x256).
- `K = 512`: number of palette colors (number of classes).
- `PALETTE_MODE`: `"kmeans"` learns the palette from data; `"grid"` uses a fixed 8x8x8 color grid.
- `USE_DILATION`: if `True`, convolutions are dilated (they look at spaced-out pixels to see more context).
- `STRIDE, OFF = 4, 2`: the network output is a quarter of the image size (64x64). To compare with the 256x256 labels, one pixel per 4x4 block is taken (offset 2, roughly the center).
- `if PALETTE_MODE == "grid": K = 512`: because 8x8x8 is exactly 512.

**Training:**

- `SEED`: a fixed number for reproducibility.
- `BATCH_SIZE = 32`: 32 images are processed together in every training step.
- `EPOCHS = 30`: one epoch is one pass over the whole training set.
- `LR = 2e-4`: the learning rate, the size of each learning step.
- `WEIGHT_LAMBDA`: strength of the weighting for rare colors.
- `N_TRAIN`: if set, only that many images are used (quick experiments).
- `NUM_WORKERS = 2`: number of processes that prepare data.

**Decoding:** `LINE_MIX = 1.0` (full multiplication with the line) and `TEMP = 0.4` (softmax temperature, explained below).

**Previous dataset:** `OLD_CACHE_TAR` is the path to an earlier version of the dataset on Drive. `SAVE_DATASET_TO_DRIVE` decides whether the new dataset is saved to Drive.

**Run mode:** `TRAIN` (train or only evaluate), `RESUME` (continue from the last epoch), `RUN_OVERFIT_TEST` and `RUN_SPEED_TEST` (optional tests), `EVAL_WEIGHTS` (which weights to load).

**File names:**

```python
TAG = f"paper_{PALETTE_MODE}_K{K}_n{N_TRAIN or 'all'}"
```

A tag that identifies the version, for example `paper_kmeans_K512_nall`. `f"..."` inserts variables into the text. Every file path is built with this TAG so different versions never get mixed up.

**Helper functions in the configuration:**

```python
def seed_everything(s):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)
```

Sets all random number generators to the same seed so runs are reproducible.

```python
def safe_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)
```

Writes to a temporary file first and then replaces the real file. If Colab disconnects in the middle of saving, the previous file stays intact.

```python
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
use_amp = device.type == "cuda"
```

Uses the GPU if available, otherwise the CPU. `use_amp` means "use mixed precision" (explained later).

### 3) Restore the dataset from Drive

```python
def split_ready(sub): ...
```

Checks that, for each of the three splits (train, val, test), the folder `sub` (for example `color`) exists and is not empty. `check_images()` checks that both `color` and `line` are ready.

Three steps, in order of priority:

1. If `CACHE_TAR` (the full version for this TAG) exists on Drive, extract it with `tar -xf`.
2. Otherwise, if `OLD_CACHE_TAR` exists, extract the old dataset, rename its folder (`os.rename`) and delete the old `label` folders (they were built for 128 colors).
3. If neither exists, `images_ready` stays false and the following cells download from Kaggle.

If `TRAIN=False` and no dataset is found, it stops with `raise RuntimeError`.

### 4) Download from Kaggle (only if the dataset was not found on Drive)

This cell is wrapped in `if not images_ready:`.

```python
ROOT = kagglehub.dataset_download("ktaebum/anime-sketch-colorization-pair")
```

Downloads the dataset and returns its local path.

```python
all_paths = []
for ext in ("png", "jpg", "jpeg"):
    all_paths += glob.glob(f"{ROOT}/**/*.{ext}", recursive=True)
```

Finds all images in all subfolders (`**` means any depth).

```python
train_all = sorted(p for p in all_paths if f"{os.sep}train{os.sep}" in p)
```

The paths that contain a `train` folder. `val_all` is built the same way.

```python
rng = random.Random(SEED); rng.shuffle(train_all); rng.shuffle(val_all)
```

Shuffles the lists (with a fixed seed).

```python
half = len(val_all) // 2
train_paths, val_paths, test_paths = train_all, val_all[:half], val_all[half:]
```

Splits the dataset's validation set in half: the first half is used for validation and the second half for the test set.

If `N_TRAIN` is set, all three lists are shortened.

### 5) Detect the color half and the sketch polarity

Every file of the dataset consists of two halves (the colored image and the sketch side by side).

```python
def split_halves(img_bgr):
    w = img_bgr.shape[1] // 2
    return img_bgr[:, :w], img_bgr[:, w:]
```

Splits the image into a left and a right half. (`shape[1]` is the width.)

For 50 images, the mean **saturation** (HSV color space) of each half is computed. The half with more color is the colored one:

```python
COLOR_SIDE = "left" if np.mean(sat_left) > np.mean(sat_right) else "right"
```

`get_pair` then returns `(color, sketch)` based on this.

Next, the mean brightness of the sketches is computed. If it is below 0.5 (a dark background), `INVERT_SKETCH=True`, so the network always sees **dark lines on a white background**. At the end, three samples are shown so you can verify visually.

### 6) Build the cache (256x256 images)

```python
def process_one(args):
    idx, path, split = args
    ...
```

For one image:

- If the output files already exist, skip it.
- `cv2.imread(path)` reads the image (returns `None` if it is broken).
- `get_pair` separates the colored image and the sketch.
- `cv2.resize(..., interpolation=cv2.INTER_AREA)` shrinks them to 256x256. `INTER_AREA` gives better quality when shrinking.
- The sketch is converted to grayscale (`COLOR_BGR2GRAY`) and inverted if needed (`255 - sketch`).
- Both are saved with `cv2.imwrite`.

```python
with ThreadPoolExecutor(8) as ex:
    ok = list(tqdm(ex.map(process_one, jobs), ...))
```

Runs 8 jobs in parallel and shows a progress bar.

### 7) The color palette

**Why the Lab color space?** In Lab, the numeric distance between colors is closer to how different they look to the eye. `L` is lightness; `a` and `b` encode color.

```python
def load_rgb01(path): ...
```

Reads an image, converts BGR to RGB and scales values to the range 0 to 1.

**`grid` mode:** 8 levels per channel (for example 0.06, 0.19, ...) combined in all possible ways with `meshgrid` give 512 colors, which are then converted to Lab.

**`kmeans` mode:**

- If the palette was already saved on Drive, it is loaded.
- Otherwise 1500 training images are chosen and 400 random pixels (in Lab) are taken from each (about 600,000 pixels).
- `MiniBatchKMeans(n_clusters=K).fit(pix)` groups these pixels into 512 clusters. The center of each cluster is one palette color.
- The palette is saved with `np.save`.

`PALETTE_RGB` is the same palette in RGB (for display and lookup). At the end, a picture of the palette (sorted by lightness) is plotted.

### 8) Labels and class weights

```python
tree = cKDTree(PALETTE_LAB)
```

A structure that makes finding the nearest palette color for every pixel fast.

```python
def label_one(args):
    ...
    lab = cv2.cvtColor(load_rgb01(...), cv2.COLOR_RGB2LAB)
    _, idx = tree.query(lab.reshape(-1, 3), workers=1)
    cv2.imwrite(out, idx.reshape(IMG, IMG).astype(np.uint16))
```

The colored image is converted to Lab and flattened to a list of 65,536 pixels (3 numbers each). For every pixel the index of the nearest palette color (`idx`) is found, and the result is saved as a 256x256 map. The `uint16` (16-bit) type is required because indices go up to 511 and do not fit in 8 bits (maximum 255).

**Counting classes:**

```python
lab = cv2.imread(..., cv2.IMREAD_UNCHANGED)[::4, ::4]
counts += np.bincount(lab.ravel().astype(np.int64), minlength=K)
```

Every label map is subsampled with a step of 4 (for speed), and `bincount` counts how many times each color appears.

**Weights:**

```python
freq = counts / counts.sum()
w = 1.0 / ((1 - WEIGHT_LAMBDA) * freq + WEIGHT_LAMBDA / K)
w = w / (freq * w).sum()
```

Without weights, the network would just predict the white background color, because it is so frequent. This formula gives rare colors a larger weight. The last line rescales the weights so their frequency-weighted mean is 1.

### 9) Save the dataset to Drive

```python
subprocess.run(["tar", "-cf", tmp, "-C", ..., ...], check=True)
os.replace(tmp, CACHE_TAR)
```

Packs the whole cache folder into a single tar file (one large file is much faster to write to Drive than thousands of small ones). It is written to a temporary `.part` file first and then renamed.

### 10) Dataset and DataLoader

The class `AnimeColorDataset` tells PyTorch how to read the data piece by piece:

- `__init__`: stores the list of label file names.
- `__len__`: the number of samples.
- `__getitem__(i)`: prepares sample number `i`:
  - `line`: the grayscale sketch converted to a tensor of shape `1xHxW` with values from 0 to 1 (`TF.to_tensor`).
  - `label`: the label map (16-bit) converted to float.
  - `color`: only when `with_color=True`.

**Augmentation (training only):**

- `RandomResizedCrop.get_params` picks a random region (50 to 100 percent of the area).
- The same region is cropped from all three (line, label, color) and resized back to 256.
- The label uses `NEAREST` interpolation so class indices are never blended (the average of two color indices is meaningless).
- With 50 percent probability all three are flipped horizontally.

`label.squeeze(0).long()` removes the extra dimension and converts to integers (required by the loss).

**DataLoader:** hands the data over in batches. `shuffle=True` reshuffles every epoch, `pin_memory` speeds up transfer to the GPU, and `drop_last=True` drops the last incomplete batch.

### 11) The model (architecture figure)

```python
def block(i, o, s=1, d=1):
    return nn.Sequential(
        nn.Conv2d(i, o, 3, s, padding=d, dilation=d, bias=False),
        nn.BatchNorm2d(o), nn.ReLU(inplace=True))
```

One "box" of the network has three parts:

- `Conv2d`: a 3x3 convolution (filter). `i` is the number of input channels, `o` the number of output channels, `s` the stride (`stride=2` halves the size).
- `BatchNorm2d`: normalizes the values so training is more stable.
- `ReLU`: sets every negative number to zero (non-linearity).

See the [architecture table](#architecture) for the shape of every layer.

- `up` is a `ConvTranspose2d` (the opposite of a convolution; it doubles the size).
- `prob` is a plain convolution that outputs 512 numbers per pixel: the "score" (logit) of each color.
- `forward` defines the path of the data from input to output.

**After building the model:**

- `PAL_LAB_T` and `PAL_RGB_T`: the palettes as tensors on the GPU.
- `criterion = nn.CrossEntropyLoss(weight=...)`: the loss function. It measures the distance between the predicted probability distribution and the correct color, using the class weights.
- Prints the number of parameters and checks the output shape with a zero input: it should be `2 x 512 x 64 x 64`.

### 12) Helper functions

**Mixed precision (AMP):** `scaler_factory` creates a `GradScaler`. AMP runs part of the computation in float16 (half precision), which is faster on a GPU. The scaler prevents gradients from underflowing.

**`down_labels(y)`:** `y[:, OFF::STRIDE, OFF::STRIDE]` means "take one pixel out of every 4, starting at 2". It reduces the 256x256 labels to 64x64.

**`train_one_epoch`:**

1. `model.train()`: training mode (BatchNorm uses batch statistics).
2. For every batch, move the data to the GPU.
3. `optimizer.zero_grad`: reset previous gradients.
4. `with torch.autocast(...)`: forward pass with mixed precision.
5. `loss = criterion(logits.float(), y)`: the loss (in float32 for accuracy).
6. `scaler.scale(loss).backward()`: compute gradients (backpropagation).
7. `scaler.step(optimizer); scaler.update()`: update the weights.
8. Returns the mean loss (weighted by batch size).

**`evaluate`:** uses `model.eval()` (evaluation mode) and `@torch.no_grad()` (no gradients, faster). It returns four numbers:

- `loss`: the cross-entropy loss.
- `acc`: the fraction of pixels whose palette color is predicted correctly.
- `l1`: the mean absolute RGB difference between the predicted image (argmax palette color, upsampled to 256) and the real colors.
- `l1_floor`: the same L1 but for the "ideal image painted with the palette", i.e. the best result the palette allows.

**`decode(logits, temp)`** converts probabilities into colors:

1. `softmax(logits / temp)`: converts scores to probabilities. A smaller `temp` makes the distribution sharper (closer to a single color).
2. `einsum(...)`: a weighted average of the palette colors (in Lab) using these probabilities (the *annealed mean*). The result is smoother than picking a single color.
3. `F.interpolate(..., size=(IMG, IMG))`: upsample 64 to 256.
4. `cv2.cvtColor(..., COLOR_LAB2RGB)` and `clip`: back to valid RGB.

**`compose(rgb, line, mix)`:** `rgb * (1 - mix * (1 - l))`. Wherever the line is dark (`l` close to 0), the color becomes dark. With `mix=1` this is exactly the pure multiplication from the architecture figure.

**`show_samples`:** picks random samples and shows five columns: the line drawing, the argmax prediction, the smooth prediction, the final result and the real colors.

**`overfit_test`:** trains the model on only 8 images. If the loss does not get close to zero, something is broken.

**`speed_test`:** measures data-loading speed and GPU compute speed separately, so you can tell which one is the bottleneck.

### 13) The training loop

```python
optimizer = torch.optim.Adam(model.parameters(), lr=LR)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
```

- **Adam**: the method used to update the weights.
- **CosineAnnealing**: gradually reduces the learning rate from `2e-4` toward zero along a cosine curve. This is why the validation curve stabilizes near the end of training.

**Resume:** if `last_state` exists on Drive, the weights, optimizer, scheduler, history and epoch number are loaded from it.

**Every epoch:**

1. Train with `train_one_epoch` and evaluate with `evaluate` on the validation set.
2. `scheduler.step()`: lower the learning rate.
3. If the validation loss beats the best so far, the weights are saved to `CKPT_BEST`.
4. `CKPT_LAST` (the full state) is always saved.
5. The results are printed. In epoch 1 and every third epoch, sample images are shown.

**After the loop:** `CKPT_FINAL` (the weights of the last epoch) and `run_info.json` (settings and history) are saved, and the loss and L1 plots are drawn.

### 14) Validation and test

Loads the `best` weights (`load_state_dict`), runs `evaluate` on validation and test, prints the results, saves them to JSON and displays five test samples. See the [results](#results) table for the numbers.

### 15) Colorize any image

```python
def colorize_file(path, invert=None, temp=TEMP, mix=LINE_MIX):
    img = Image.open(path).convert("L").resize((IMG, IMG), Image.LANCZOS)
    x = TF.to_tensor(img)
    if invert is None:
        invert = float(x.mean()) < 0.5
    if invert:
        x = 1 - x
    xb = x.unsqueeze(0).to(device)
    logits = model(xb)
    rgb = decode(logits, temp)
    final = compose(rgb, xb.cpu(), mix)
    ...
```

- Converts the image to grayscale and resizes it to 256x256.
- If the mean brightness is below 0.5 (a dark background), the polarity is inverted.
- `unsqueeze(0)` adds a "batch" dimension (the network always works on batches).
- logits -> color (`decode`) -> multiply by the line (`compose`) -> display.

---

## Limitations and notes

- **Color ambiguity.** A line drawing does not determine colors, so large regions such as hair or clothes are often colored plausibly but differently from the ground truth.
- **Blur and low saturation.** The prediction is made at 64x64 and then upsampled; the soft decoding (annealed mean) also tends to wash colors out. Tune `TEMP` and `LINE_MIX` to trade sharpness against smoothness.
- **Domain.** The model was trained on anime-style sketches. Photographs or very different drawing styles will give poor results (this is expected from the training data, not tested).
- **Input format.** Images are resized to 256x256, so the aspect ratio changes. Pad non-square images to a square with white borders first.
- **Possible improvements:** soft-encoding of labels over several nearby colors, EMA of the weights for more stable validation, a GAN or user color hints to resolve the color ambiguity, and a higher-resolution output.
- **GPU quota.** With a free Colab account, the GPU quota can run out in the middle of training. All checkpoints live on Drive, so training can simply be resumed later.

---

## Dataset and credits

- Dataset: *Anime Sketch Colorization Pair* by `ktaebum` on Kaggle (`ktaebum/anime-sketch-colorization-pair`). Each file contains the colored image and its sketch side by side. Please check the dataset's license and content notes on Kaggle before redistributing anything derived from it, and do not commit the dataset itself to this repository.
- Architecture: based on the network figure and preprocessing description provided with the course project.

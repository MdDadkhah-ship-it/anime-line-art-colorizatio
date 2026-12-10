# Anime Line-Art Colorization

A deep learning project for automatically colorizing anime line drawings using a CNN-based encoder-decoder architecture inspired by Figure 1 of the referenced paper.

The project predicts colors from grayscale line drawings using a 512-class color palette in the CIELAB color space.

## Project Overview

- **Input:** 256×256 grayscale anime line drawings
- **Output:** 256×256 colorized images
- **Architecture:** PaperNet (CNN encoder-decoder)
- **Color palette:** 512 colors using K-means clustering in CIELAB
- **Framework:** PyTorch
- **Environment:** Google Colab

The network predicts a probability distribution over 512 color classes at 64×64 resolution. These predictions are decoded into RGB colors and upsampled to the original resolution.

The architecture does not use U-Net or skip connections.

## Notebook

The complete implementation is provided in the following Jupyter Notebook:

**[Open the English Notebook](anime_line_art_colorization_english.ipynb)**

The notebook includes:

- Dataset preparation and preprocessing
- Color palette generation and label assignment
- Network architecture implementation
- Model training and checkpoint saving
- Validation and test evaluation
- Visual comparison of predictions and ground-truth images
- Colorization of custom line drawings

The notebook is designed to run in Google Colab and uses Google Drive for persistent storage.

## Dataset

The project uses the [Anime Sketch Colorization Pair Dataset](https://www.kaggle.com/datasets/ktaebum/anime-sketch-colorization-pair) from Kaggle.

Dataset split:

| Split | Number of images |
|---|---:|
| Training | 28,448 |
| Validation | 3,545 |
| Testing | 3,545 |

All images are processed at 256×256 resolution.

## Model Evaluation

The following results were obtained using the best checkpoint.

| Metric | Validation | Test |
|---|---:|---:|
| Cross-Entropy Loss | 4.8193 | 4.8415 |
| Pixel Accuracy | 0.4175 | 0.4184 |
| RGB L1 Error | 0.0838 | 0.0841 |
| Palette Reference L1 | 0.0128 | 0.0131 |

Pixel accuracy is measured at the network's 64×64 output resolution. RGB L1 error is calculated after reconstructing the color predictions at 256×256 resolution.

## Visual Results

The following examples compare the input line drawings, intermediate color predictions, final outputs, and original color images.

![Selected test samples](test_samples_paper_kmeans_K512_nall%20%281%29.png)

## Pretrained Model

The trained model weights are available in the following GitHub Release:

**[Download Pretrained Model — v1.0.0](https://github.com/MdDadkhah-ship-it/anime-line-art-colorizatio/releases/tag/v1.0.0)**

Model file:

`best_paper_kmeans_K512_nall.pth`

The pretrained weights allow inference without repeating the training process.

The notebook also includes the color palette required for decoding model predictions.

## How to Use

1. Open the English notebook in Google Colab.
2. Set up Google Drive and the required project files.
3. Download the pretrained weights from the Release if you want to use the trained model.
4. Follow the notebook's evaluation or custom-image colorization sections.

For evaluation without training, set `TRAIN = False` and make sure the required dataset and model files are available at the configured Drive paths.

## Technologies

- Python
- PyTorch
- OpenCV
- NumPy
- Matplotlib
- Scikit-learn
- Google Colab

## Acknowledgements

- The creators of the [Anime Sketch Colorization Pair Dataset](https://www.kaggle.com/datasets/ktaebum/anime-sketch-colorization-pair).
- The research paper whose Figure 1 inspired the network architecture.

# Evaluating the Accuracy and Robustness of AI-Generated Image Detection

**Abkariyyah Ahmed · Images track**

## Overview and results

**Research question:** Does a CNN outperform logistic regression on CIFAKE, and does its advantage survive blur and JPEG compression? Both models use the same seed-42 training/validation split and official 20,000-image test set. The CNN achieved **95.25% clean test accuracy**, versus **68.62%** for the converged baseline, a **26.63 percentage point** gain. Under stronger Gaussian blur, CNN accuracy fell to **64.575%**, below the baseline's **65.92%**. These are CIFAKE results, not a general authenticity guarantee.

The [report PDF](report/CIFAKE_Final_Report.pdf) contains the full comparison, training evidence, EDA, error examples, limitations, and citations. The [saved metrics and training records](results/README.md) and [selected CNN checkpoint](models/selected_cnn.pt) are available directly in the repository.

## Dataset and method

Download [CIFAKE](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images) separately, or let the [training notebook](notebooks/CIFAKE_Colab_Training.ipynb) retrieve it with KaggleHub. Its real images originate from CIFAR-10; Bird and Lotfi generated the synthetic images with Stable Diffusion 1.4. Set `DATA_ROOT` to the folder containing `train/REAL`, `train/FAKE`, `test/REAL`, and `test/FAKE`. The dataset has 100,000 official training images and 20,000 official test images, with balanced real/fake classes.

The preparation code hashes decoded 32 x 32 RGB pixels. It excluded 920 duplicate training images and 378 training images matching official test pixels before the stratified seed-42 split. The retained manifest has **78,961 training** and **19,741 validation** images; the original **20,000 test** images were preserved. Saved hashes show no exact pixel overlap among splits. Both models use RGB channels normalized to `[0, 1]`. The baseline flattens each image to 3,072 features; the CNN uses its spatial layout.

The CNN has two convolution blocks (32 and 64 channels), ReLU, max pooling, a 128-unit head, dropout, and two logits, for 544,066 parameters. Observed training/validation loss divergence motivated changing only dropout from 0.5 to 0.6. The adjusted checkpoint from epoch 14 was selected using validation loss. The original logistic regression stopped at its 1,000-iteration limit. A separate attempt changed only `max_iter` to 2,000 and converged in 1,408 iterations. The original experiments remain in the record. Model selection and robustness conditions were fixed before the official test campaign.

| Official test condition | Logistic regression accuracy | CNN accuracy |
| --- | ---: | ---: |
| Clean | 68.620% | 95.250% |
| Gaussian blur, radius 0.5 | 68.020% | 80.860% |
| Gaussian blur, radius 1.0 | 65.920% | 64.575% |
| JPEG quality 70 | 65.970% | 94.745% |
| JPEG quality 30 | 65.905% | 91.660% |

On clean test images, fake-class precision/recall/F1 were 68.90%/67.88%/68.39% for logistic regression and 95.31%/95.18%/95.25% for the CNN. The converged baseline fit took 9.7 minutes in Colab's CPU workflow; the selected CNN run took 20.2 minutes on a Tesla T4. These times use different hardware and exclude data preparation. The CNN missed 6,884 of 10,000 fake images under blur radius 1. The report discusses interpretation and limits.

## Repository structure

- `cifake/`: data audit, EDA, model training, evaluation, and new-image inference.
- `notebooks/`: ordered Colab training, baseline continuation, and frozen-model test workflows.
- `results/`: selected, byte-for-byte saved records and small figures.
- `models/`: selected CNN and baseline files for inference, with hashes documented in `results/README.md`.
- `scripts/verify_final_artifacts.py`: checks the three provided export archives, hashes, splits, frozen selection, and test predictions without retraining.
- `scripts/build_final_report.py`: reconstructs the programmatic report layout and figures from saved records in ignored `dist/report_rebuild/`; it does not overwrite the manually revised final report.
- `tests/`: synthetic-fixture checks; their metrics are not CIFAKE results.
- `report/`: final report PDF and figures.
- `artifacts/colab_run/`: ignored local extraction of Colab exports, if obtained separately.

## Install and reproduce

Use Python 3.12 or a compatible Colab runtime. Create an environment, install the project dependencies, and run local tests:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

For a fresh full experiment, run `python scripts/create_colab_bundle.py --output dist/cifake-colab-project.zip`. Upload that ZIP to Google Drive `MyDrive/` as `cifake-colab-project.zip`; upload a copy named `cifake-colab-continuation.zip` for the later notebooks. Use a Colab GPU runtime and follow the three notebooks **in order**: [training](notebooks/CIFAKE_Colab_Training.ipynb), [baseline continuation](notebooks/CIFAKE_Colab_Continuation.ipynb), and [final frozen-model evaluation](notebooks/CIFAKE_Colab_Final_Test.ipynb). They use the package in `cifake/`, Google Drive for persistent artifacts, and KaggleHub for CIFAKE. Follow the training notebook's observed-curve decision step and the final notebook's explicit approval gate. A fresh experiment produces new runs and hashes; the saved run is documented in `results/`.

To inspect preparation and EDA locally after downloading CIFAKE:

```bash
DATA_ROOT=/path/to/cifake
python -m cifake prepare --data-root "$DATA_ROOT" --out artifacts/manifest
python -m cifake eda --data-root "$DATA_ROOT" --manifest artifacts/manifest/train_validation_manifest.csv --out artifacts/eda
```

The selected [models](models/) (about 2.2 MB total), key [result records and figures](results/README.md), and final report are provided directly. The full Colab exports, including per-image predictions, manifests, logs, and the unselected CNN checkpoint, remain outside Git. For a full integrity audit, obtain `cifake-artifacts-export.zip`, `cifake-continuation-export.zip`, and `cifake-final-test-export.zip` from the author, verify their SHA-256 values below, and extract them in that order into `artifacts/colab_run/`:

| Export | SHA-256 |
| --- | --- |
| Original | `6e8fdfed10bea13ce01710992dffac9978431d2fb02f437f7ad9b15cf77a3b91` |
| Continuation | `f111f481fc3b0786f90a102ef115a4689a9ddb6e3c27ea147d26743e9ec5299b` |
| Final test | `4d5beaecdfa8dd88f719120c917a7d22588b5a1a159124510b960959c5aef686` |

```bash
mkdir -p artifacts/colab_run
unzip -n /path/to/cifake-artifacts-export.zip -d artifacts/colab_run
unzip -n /path/to/cifake-continuation-export.zip -d artifacts/colab_run
unzip -n /path/to/cifake-final-test-export.zip -d artifacts/colab_run
python scripts/verify_final_artifacts.py --downloads /directory/with/all/three/zips --artifacts artifacts/colab_run
```

To reconstruct the original programmatic figures and report layout from this archived run, install the document dependencies and run:

```bash
python -m pip install -r requirements-report.txt
python scripts/build_final_report.py
```

This writes to ignored `dist/report_rebuild/`; it leaves the manually edited final PDF in `report/` untouched. The source package also generates the EDA, training, confusion, robustness, and mistake figures used in the analysis.

The archived models were created with Python 3.13.18, scikit-learn 1.6.1, and PyTorch 2.14.1+cu130. Use the recorded Colab environment to load the saved scikit-learn model; cross-version model loading is not guaranteed.

## New-image demonstration

Run inference on a genuinely new image with known provenance:

```bash
python -m cifake infer --image /path/to/new-image.jpg --model models/selected_cnn.pt --model-type cnn --device cpu
```

The utility converts the image to RGB, resizes it to 32 x 32, and prints the predicted class and fake probability. This study used one synthetic generator, low-resolution images, and only two controlled image transformations. A new image may differ substantially from CIFAKE; the output is not proof of authenticity or a basis for accusing someone of fabricating an image.

No video presentation is currently included with this submission.

## References and attribution

- Jordan J. Bird and Ahmad Lotfi, [*CIFAKE: Image Classification and Explainable Identification of AI-Generated Synthetic Images*](https://doi.org/10.1109/ACCESS.2024.3356122), *IEEE Access*, 2024.
- [CIFAKE dataset on Kaggle](https://www.kaggle.com/datasets/birdy654/cifake-real-and-ai-generated-synthetic-images); real images originate from [CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html).
- [Course project requirements](https://sacredfuel.github.io/data-science-fa26/project2/).

The original [submitted proposal](<AI_Image_Detection_Project_Proposal (1).pdf>) and [preliminary notebook](CIFAKE_Image_Detection.ipynb) are preserved. AI assistance helped structure and implement the pipeline, Colab notebooks, verification code, documentation, and an earlier report draft. The author manually revised the final report and remains responsible for reviewing the code, interpreting the results, recording the video, and submitting the work. No external implementation code was copied into this repository.

# CIFAR-10 Image Classification with a CNN

An educational computer vision project that builds and evaluates a convolutional neural network in PyTorch. The model learns to classify 32-by-32 color images into the ten CIFAR-10 categories.

## Learning goals

- Load an image dataset and inspect its classes and examples.
- Apply training-only augmentation and normalize image tensors.
- Build a CNN with convolution, activation, pooling, and fully connected layers.
- Train with mini-batches and monitor validation loss and accuracy.
- Keep the test set separate until final evaluation.
- Report overall and per-class performance and inspect common mistakes.

## Files

| File | Description |
| --- | --- |
| [`CNN_for_CIFAR10.ipynb`](CNN_for_CIFAR10.ipynb) | Guided end-to-end image classification workflow |
| [`requirements.txt`](requirements.txt) | Python dependencies |

CIFAR-10 is downloaded automatically by `torchvision` the first time the notebook runs. The downloaded files are local data and are excluded from Git.

## Run locally

Use Python 3.10 or newer. From this folder, create and activate a virtual environment:

```bash
python -m venv .venv
```

```bash
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
jupyter lab
```

Open `CNN_for_CIFAR10.ipynb` and run the cells from top to bottom. A CUDA-capable GPU can reduce training time; the notebook also supports CPU execution.

## Workflow

1. Download CIFAR-10 and inspect example images and class names.
2. Create training and validation partitions from the training split; reserve the official test split for final evaluation.
3. Apply random crop and horizontal flip augmentation to training images only, then normalize all image splits consistently.
4. Train a CNN and select its best weights using validation loss with early stopping.
5. Evaluate once on the held-out test split and review class-level accuracy and a confusion matrix.

## Results and learning from one saved run

The notebook includes its saved outputs and a CPU run using the documented split and seed:

- **Test accuracy:** 78.07%.
- **Best validation checkpoint:** epoch 11, with 78.0% validation accuracy. Training stopped after epoch 16 when validation loss did not improve for the configured patience window.
- **Class range:** automobile performed best at 92.1%; cat performed lowest at 44.9%.

The training and validation accuracy curves finish close together (77.4% and 77.3% at the final epoch), while validation loss fluctuates and reaches its minimum before the last epoch. That supports selecting the checkpoint by validation loss instead of using the final weights. The confusion matrix is strongest on its diagonal, with visible cat-to-dog errors; the class-level results show why overall accuracy alone can hide uneven performance. These are observations from one saved run, not a guarantee for other splits or training runs.

## Scope

This is a learning project. Results depend on the architecture, training budget, and random split. The notebook is intended to demonstrate the workflow rather than claim state-of-the-art CIFAR-10 performance.

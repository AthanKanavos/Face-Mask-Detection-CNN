# Real-Time Detection of Face Mask Usage Using Convolutional Neural Networks

TensorFlow/Keras implementation of the convolutional neural network architectures presented in the paper:

**Real-Time Detection of Face Mask Usage Using Convolutional Neural Networks**

This repository accompanies the associated publication and provides a TensorFlow/Keras implementation of the proposed methodology.

## Task

Binary face mask image classification:

- `WithMask`
- `WithoutMask`

## Dataset

The paper uses the Kaggle **Face Mask 12K Images Dataset**:

```text
https://www.kaggle.com/datasets/ashishjangra27/face-mask-12k-images-dataset
```

The publication reports:

| Class | Train | Validation | Test |
|---|---:|---:|---:|
| With Mask | 5000 | 400 | 483 |
| Without Mask | 5000 | 400 | 509 |
| **Total** | **10000** | **800** | **992** |

Expected directory structure:

```text
dataset/
├── Train/
│   ├── WithMask/
│   └── WithoutMask/
├── Validation/
│   ├── WithMask/
│   └── WithoutMask/
└── Test/
    ├── WithMask/
    └── WithoutMask/
```

Folder names are matched case-insensitively.

## CNN Architectures

### Architecture 1

```text
(Conv2D → BatchNormalization → MaxPooling2D → Dropout) ×3
→ Flatten
→ Dropout
→ Dense(256)
→ Softmax Output
```

### Architecture 2

```text
(Conv2D → MaxPooling2D → Dropout) ×3
→ Flatten
→ Dropout
→ Dense(256)
→ Softmax Output
```

### Architecture 3

```text
(Conv2D → BatchNormalization → Dropout) ×3
→ Flatten
→ Dropout
→ Dense(256)
→ Softmax Output
```

### Architecture 4

```text
(Conv2D → BatchNormalization → MaxPooling2D) ×3
→ Flatten
→ Dropout
→ Dense(256)
→ Softmax Output
```

## Implementation Details

The implementation follows the methodology presented in the paper and uses the following configuration:

- Input size: `224 × 224 × 3`
- Binary softmax classification
- Kernel size: `3 × 3`
- Filter progression: `32 → 64 → 128`
- Activation: ReLU
- Optimizer: Adam
- Learning rate: `1e-3`
- Loss: Sparse categorical cross-entropy
- Dense layer: `256` units
- Block dropout: `0.25`
- Dense dropout: `0.50`
- Default epochs: `20`
- Data augmentation
- Early stopping
- Model checkpointing
- Learning-rate reduction
- Random seed: `42`

## Project Structure

```text
Face-Mask-Detection-CNN/
├── README.md
├── LICENSE
├── requirements.txt
├── train.py
├── evaluate.py
├── predict.py
├── realtime.py
├── .gitignore
├── outputs/
└── src/
    ├── __init__.py
    ├── data.py
    ├── models.py
    └── utils.py
```

## Installation

```bash
python -m venv .venv
```

Windows:

```bash
.venv\Scripts\activate
```

Linux/macOS:

```bash
source .venv/bin/activate
```

```bash
pip install -r requirements.txt
```

## Training

Example for Architecture 3:

```bash
python train.py \
  --data-dir "path/to/dataset" \
  --architecture 3 \
  --batch-size 256 \
  --epochs 20
```

Batch sizes evaluated in the paper:

```text
128, 256, 512
```

## Evaluation

```bash
python evaluate.py \
  --data-dir "path/to/dataset" \
  --model-path "outputs/architecture_3/best_model.keras"
```

## Prediction

```bash
python predict.py \
  --model-path "outputs/architecture_3/best_model.keras" \
  --image-path "path/to/face-image.jpg"
```

## Real-Time Webcam Detection

```bash
python realtime.py \
  --model-path "outputs/architecture_3/best_model.keras"
```

Press `q` to close the webcam window.

## Published Results

At 20 epochs, the publication reports:

| Architecture | Batch Size | Final Loss | Final Accuracy |
|---|---:|---:|---:|
| Architecture 1 | 256 | 0.0432 | 98.44% |
| Architecture 2 | 128 | 0.0590 | 98.08% |
| Architecture 3 | 256 | 0.0029 | 99.89% |
| Architecture 4 | 512 | 0.0054 | 99.83% |

Results may vary depending on the software environment, preprocessing pipeline, random initialization, hyperparameter configuration, and hardware platform.

## Citation

If you use this implementation in your research, please cite the original paper.

```bibtex
@article{DBLP:journals/computers/KanavosPAMK24,
  author       = {Athanasios Kanavos and
                  Orestis Papadimitriou and
                  Khalil Al{-}Hussaeni and
                  Manolis Maragoudakis and
                  Ioannis Karamitsos},
  title        = {Real-Time Detection of Face Mask Usage Using Convolutional Neural
                  Networks},
  journal      = {Comput.},
  volume       = {13},
  number       = {7},
  pages        = {182},
  year         = {2024},
  url          = {https://doi.org/10.3390/computers13070182},
  doi          = {10.3390/COMPUTERS13070182},
  timestamp    = {Thu, 22 Aug 2024 20:24:46 +0200},
  biburl       = {https://dblp.org/rec/journals/computers/KanavosPAMK24.bib},
  bibsource    = {dblp computer science bibliography, https://dblp.org}
}
```

## License

This project is released under the MIT License.

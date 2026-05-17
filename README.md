# LSE Gesture Recognition with Hand Landmark Features

## Overview

This repository contains a Julia-based machine learning project for Spanish Sign Language (LSE) gesture recognition.
The work combines classical classifiers, neural networks, and deep learning experiments using hand landmark features extracted from MediaPipe. Developed for Machine Learning subject in Universidade da Coruña.

## Objective

Predict LSE gestures and letter classes from hand landmark data.
The project demonstrates end-to-end machine learning workflows, from dataset creation and feature preprocessing to model training and real-time inference.

## Key Features

- **Multiple modeling approaches**: decision trees, kNN, SVM, feedforward neural networks, convolutional networks, and symbolic DoME.
- **Hand landmark dataset support**: uses landmark CSV data for gesture classification.
- **Real-time demo integration**: includes a Julia-based live inference demo using MediaPipe.
- **Reusable utilities**: shared helper modules for normalization, one-hot encoding, accuracy, and confusion matrix evaluation.
- **Experiment-focused**: structured for research and testing.

## Project Structure

```
Práctica2/
├── README.md
├── helpers/
│   ├── solutions.jl
│   └── solutions2.jl
├── models/
│   └── hand_landmarker.task
├── src/
│   ├── artificial_neural_network.jl
│   ├── decision_trees.jl
│   ├── deep_learning.jl
│   ├── k_nearest_neighbors.jl
│   ├── support_vector_machine.jl
│   └── symdome.jl
└── tools/
    ├── generate_dataset.py
    └── lse_realtime.jl
```

Note: Dataset is available in ([Spanish Sign Language Alphabet (Static)](https://www.kaggle.com/datasets/kirlelea/spanish-sign-language-alphabet-static/data))

## Usage

### Generate the dataset

Create or regenerate the landmark dataset:

```bash
python tools/generate_dataset.py
```

### Run model scripts

Execute any Julia model script from the repository root:

```bash
julia src/decision_trees.jl
julia src/k_nearest_neighbors.jl
julia src/support_vector_machine.jl
julia src/artificial_neural_network.jl
julia src/deep_learning.jl
julia src/symdome.jl
```

### Launch real-time demo

Run the live gesture inference demo:

```bash
julia tools/lse_realtime.jl
```

## Model Architecture

### Data processing pipeline

1. **Data loading**: Load landmark CSV data or image batches.
2. **Normalization**: Apply min-max or zero-mean normalization for model stability.
3. **Encoding**: Convert class labels to one-hot format for classification.
4. **Training**: Train models using classical and neural network methods.
5. **Evaluation**: Measure performance using accuracy and confusion matrices.

### Model details

- `decision_trees.jl` — decision tree classification using landmark features.
- `k_nearest_neighbors.jl` — nearest-neighbor classification.
- `support_vector_machine.jl` — SVM classification pipeline.
- `artificial_neural_network.jl` — feedforward neural network training.
- `deep_learning.jl` — convolutional neural network experiments with cross-validation.
- `symdome.jl` — symbolic DoME classification.

## Model Performance

This project is designed for experimentation and learning rather than production deployment.
Expected outputs include model accuracy, validation metrics, and confusion matrix summaries for each approach.

## Script Content

- `src/decision_trees.jl` — classical decision tree modeling.
- `src/k_nearest_neighbors.jl` — kNN classification example.
- `src/support_vector_machine.jl` — support vector machine training.
- `src/artificial_neural_network.jl` — dense neural network architecture.
- `src/deep_learning.jl` — CNN experiments and image preprocessing.
- `src/symdome.jl` — symbolic decision modeling.
- `tools/generate_dataset.py` — landmark dataset extraction from MediaPipe.
- `tools/lse_realtime.jl` — real-time hand landmark inference demo.

## Technologies Used

- **Julia**: primary development language.
- **Flux**: neural network training framework.
- **JLD2 / FileIO**: data serialization and loading.
- **ImageTransformations**: image preprocessing.
- **Statistics**: normalization and evaluation metrics.
- **Python**: dataset generation and MediaPipe integration.
- **MediaPipe**: hand landmark detection.

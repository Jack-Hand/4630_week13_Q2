# Breast Cancer Classification using Neural Networks

## Project Overview
This project implements a deep learning solution for binary classification of breast cancer tumors. Using the Breast Cancer Wisconsin (Diagnostic) Dataset, the model identifies whether a tumor is Malignant or Benign based on 30 computed physicochemical properties of cell nuclei.

## Architecture
The model is built using TensorFlow/Keras with a sequential architecture:
* Input Layer: 30 features (standardized).
* Hidden Layer 1: 16 neurons, ReLU activation.
* Hidden Layer 2: 8 neurons, ReLU activation.
* Output Layer: 1 neuron, Sigmoid activation (for binary probability).

### Optimization & Training
* Optimizer: Adam
* Loss Function: Binary Cross-Entropy
* Epochs: 50

## Dataset Details
* Total Samples: 569
* Features: 30
* Data Split: 
    * 64% Training
    * 16% Validation
    * 20% Testing

## Experimental Results
The model achieved high performance, demonstrating effective generalization on unseen data:
* Test Accuracy: 96.49%
* Test Loss: 00.0612

## Requirements
To run this code locally, you will need:
* Python
* TensorFlow / Keras
* Scikit-learn
* Pandas
* NumPy

## How to Run
1.  Clone the Repository:
    git clone git@github.com:Jack-Hand/4630_week13_Q2.git
    cd 4630_week13_Q2
    
2.  Install Dependencies:
    pip install tensorflow scikit-learn pandas numpy

3.  Execute the Script:
    python Week13_4630.py

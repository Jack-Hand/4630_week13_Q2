import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import load_breast_cancer
import tensorflow as tf
from keras import layers, models 

# Data Loading and Preprocessing 
data = load_breast_cancer()
X = data.data
y = data.target

# Split data into training, validation, and test sets 
X_train_full, X_test, y_train_full, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
X_train, X_val, y_train, y_val = train_test_split(X_train_full, y_train_full, test_size=0.2, random_state=42)

# Scale numerical features using StandardScaler 
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_val = scaler.transform(X_val)
X_test = scaler.transform(X_test)

# Define architecture which includes layers, neurons, and activation functions 
model = models.Sequential([
    layers.Dense(16, activation='relu', input_shape=(X_train.shape[1],)),
    layers.Dense(8, activation='relu'),
    layers.Dense(1, activation='sigmoid') # Sigmoid activation for binary classification 
])

# Using Binary Cross-Entropy as the loss function and Adam optimizer for training
model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])

# Training the model and monitoring validation set performance 
history = model.fit(X_train, y_train, epochs=50, batch_size=32, validation_data=(X_val, y_val), verbose=0)

# Evaluate on unseen test set to assess generalization 
test_loss, test_acc = model.evaluate(X_test, y_test)
print(f"Test Accuracy: {test_acc:.4f}")
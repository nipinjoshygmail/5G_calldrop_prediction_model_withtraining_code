"""
5G Network Dropped Connection Prediction Pipeline
============================================
This script demonstrates a hybrid big data + deep learning workflow:
1. PySpark for ETL, feature engineering, and preprocessing
2. PyTorch for building and training a neural network classifier

Author: AI Assistant
Dataset: 5g_network_data.csv
"""

# ============================================================================
# SECTION 1: IMPORTS AND DEPENDENCIES
# ============================================================================

# PySpark imports for big data processing
from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when
from pyspark.ml.feature import StringIndexer, StringIndexerModel, VectorAssembler, StandardScaler, StandardScalerModel, OneHotEncoder
from pyspark.ml import Pipeline

# PyTorch imports for deep learning
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader

# Standard data science libraries
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix
import warnings
warnings.filterwarnings('ignore')
import json
import os

print("✓ All libraries imported successfully")


# ============================================================================
# SECTION 2: INITIALIZE SPARK SESSION
# ============================================================================

# Create a SparkSession - the entry point for PySpark functionality
# This allows us to work with distributed data processing
spark = SparkSession.builder \
    .appName("5G Dropped Connection Prediction") \
    .config("spark.driver.memory", "4g") \
    .getOrCreate()

print(f"✓ Spark Session created: {spark.version}")


# ============================================================================
# SECTION 3: DATA LOADING
# ============================================================================

# Load the CSV file into a Spark DataFrame
# header=True: First row contains column names
# inferSchema=True: Automatically detect data types (int, float, string, etc.)
df = spark.read.csv(
    "5g_network_data.csv", 
    header=True, 
    inferSchema=True
)

print(f"✓ Dataset loaded: {df.count()} rows, {len(df.columns)} columns")
print("\nSchema:")
df.printSchema()

# Display first few rows to understand the data
print("\nSample Data:")
df.show(5, truncate=False)


# ============================================================================
# SECTION 4: DATA CLEANING & TARGET ENCODING
# ============================================================================

# Convert the target variable 'Dropped Connection' to binary integer (0 or 1)
# This is necessary because PyTorch expects numeric labels
# TRUE/True/"TRUE" → 1 (call was dropped)
# FALSE/False/"FALSE" → 0 (call was not dropped)
df = df.withColumn(
    "Dropped_Call_Label",
    when(col("Dropped Connection").cast("string").isin("TRUE", "True", "true", "1"), 1)
    .otherwise(0)
)

# Similarly, convert 'VoNR Enabled' (Voice over New Radio) to binary
# VoNR is a 5G feature - we want to see if it affects call drops
df = df.withColumn(
    "VoNR_Enabled_Int",
    when(col("VoNR Enabled").cast("string").isin("TRUE", "True", "true", "1"), 1)
    .otherwise(0)
)

print("✓ Target variable and VoNR Enabled converted to integers")


# ============================================================================
# SECTION 5: DEFINE FEATURE COLUMNS
# ============================================================================

# NUMERICAL FEATURES: Continuous values that don't need encoding
numerical_features = [
    "Signal Strength (dBm)",      # Signal quality indicator
    "Download Speed (Mbps)",       # Mbps - download throughput
    "Upload Speed (Mbps)",         # Mbps - upload throughput
    "Latency (ms)",        # Network delay - lower is better
    "Jitter (ms)",         # Variation in latency - lower is better
    "Battery Level (%)",       # Device battery percentage
    "Temperature (°C)",         # Device temperature in Celsius
    "Connected Duration (min)",   # Number of devices on the network
    "Handover Count",           # Number of tower handoffs
    "Data Usage (MB)",         # Current data consumption
    "Ping to Google (ms)",     # Response time to external server
    "VoNR_Enabled_Int"    # Our converted binary feature
]

# CATEGORICAL FEATURES: Text values that need to be encoded into numbers
# Neural networks can't process text directly, so we'll use:
# 1. StringIndexer: Convert strings to indices (e.g., "Carrier A" → 0, "Carrier B" → 1)
# 2. OneHotEncoder: Convert indices to binary vectors (one-hot encoding)
categorical_features = [
    "Location",            # Geographic location of the call
    "Network Type",        # 5G NSA, 5G SA, 4G, etc.
    "Device Model",        # Phone model
    "Carrier",            # Telecom provider
    "Band",               # Frequency band used
    "Network Congestion Level"  # High/Medium/Low traffic level
]

print(f"✓ Identified {len(numerical_features)} numerical and {len(categorical_features)} categorical features")


# ============================================================================
# SECTION 6: BUILD PYSPARK ML PIPELINE
# ============================================================================

# A Pipeline chains multiple transformers together for cleaner code
# Think of it as a assembly line: raw data → indexing → encoding → assembly → scaling

stages = []  # We'll add each transformation stage here

# STEP 6.1: String Indexing
# Convert categorical text columns to numeric indices
# Example: ["5G NSA", "4G", "5G NSA"] → [0, 1, 0]
indexers = [
    StringIndexer(
        inputCol=col, 
        outputCol=f"{col}_Index",
        handleInvalid="keep"  # Keep unknown categories instead of erroring out
    )
    for col in categorical_features
]
stages += indexers

# STEP 6.2: One-Hot Encoding
# Convert indexed categories to binary vectors
# Example: Index 0 → [1, 0, 0], Index 1 → [0, 1, 0], Index 2 → [0, 0, 1]
# This prevents the model from assuming ordinal relationships (e.g., 0 < 1 < 2)
indexed_cols = [f"{col}_Index" for col in categorical_features]
encoder = OneHotEncoder(
    inputCols=indexed_cols,
    outputCols=[f"{col}_OHE" for col in categorical_features],
    handleInvalid="keep"  # Handle unseen categories gracefully
)
stages.append(encoder)

# STEP 6.3: Vector Assembly
# Combine all features (numerical + encoded categorical) into a single vector
# This is the format expected by Spark ML algorithms and our scaler
encoded_cols = [f"{col}_OHE" for col in categorical_features]
assembler = VectorAssembler(
    inputCols=numerical_features + encoded_cols,
    outputCol="features_unscaled",
    handleInvalid="skip"  # Skip rows with invalid values
)
stages.append(assembler)

# STEP 6.4: Feature Scaling (Standardization)
# Scale features to have mean=0 and std=1
# This is CRITICAL for neural networks because:
# - Features with different scales can dominate the loss function
# - Gradient descent converges much faster with normalized inputs
scaler = StandardScaler(
    inputCol="features_unscaled",
    outputCol="features",
    withMean=True,  # Center the data (subtract mean)
    withStd=True    # Scale to unit variance
)
stages.append(scaler)

# Build and fit the pipeline on the entire dataset
pipeline = Pipeline(stages=stages)
pipeline_model = pipeline.fit(df)

# Transform the data through all pipeline stages
df_transformed = pipeline_model.transform(df)

print("✓ PySpark ML Pipeline completed:")
print(f"  - {len(indexers)} StringIndexers")
print(f"  - 1 OneHotEncoder")
print(f"  - 1 VectorAssembler")
print(f"  - 1 StandardScaler")


# ============================================================================
# SECTION 7: TRAIN-TEST SPLIT
# ============================================================================

# Split the data into training (80%) and testing (20%) sets
# The seed ensures reproducibility - same split every time you run the code
train_df, test_df = df_transformed.randomSplit([0.8, 0.2], seed=42)

print(f"✓ Data split completed:")
print(f"  - Training set: {train_df.count()} samples")
print(f"  - Test set: {test_df.count()} samples")


# ============================================================================
# SECTION 8: SPARK → PANDAS → PYTORCH CONVERSION
# ============================================================================

# STEP 8.1: Convert Spark DataFrames to Pandas
# Spark is great for big data processing, but PyTorch works with tensors
# We need to bridge these two ecosystems
train_pd = train_df.select("features", "Dropped_Call_Label").toPandas()
test_pd = test_df.select("features", "Dropped_Call_Label").toPandas()

print("✓ Converted Spark DataFrames to Pandas")

# STEP 8.2: Extract features and labels
# The 'features' column contains DenseVector objects from Spark
# We need to convert these to NumPy arrays, then to PyTorch tensors

def extract_features_labels(pandas_df):
    """
    Extract feature vectors and labels from Pandas DataFrame.
    
    Args:
        pandas_df: DataFrame with 'features' (DenseVector) and 'Dropped_Call_Label' (int)
    
    Returns:
        X: Feature matrix as NumPy array
        y: Label vector as NumPy array
    """
    # Convert DenseVector to list, then to NumPy array
    X = np.array([row.toArray() for row in pandas_df['features']])
    y = pandas_df['Dropped_Call_Label'].values
    return X, y

X_train, y_train = extract_features_labels(train_pd)
X_test, y_test = extract_features_labels(test_pd)

print(f"✓ Features extracted:")
print(f"  - X_train shape: {X_train.shape}")
print(f"  - X_test shape: {X_test.shape}")

# STEP 8.3: Convert to PyTorch tensors
# FloatTensor for features (neural networks work with floats)
# FloatTensor for labels as well (required by BCEWithLogitsLoss)
X_train_tensor = torch.FloatTensor(X_train)
y_train_tensor = torch.FloatTensor(y_train).reshape(-1, 1)  # Reshape to (n, 1) for BCELoss

X_test_tensor = torch.FloatTensor(X_test)
y_test_tensor = torch.FloatTensor(y_test).reshape(-1, 1)

print(f"✓ Converted to PyTorch tensors:")
print(f"  - X_train_tensor: {X_train_tensor.shape}")
print(f"  - y_train_tensor: {y_train_tensor.shape}")

# Get the input feature dimension (number of features after all transformations)
input_dim = X_train_tensor.shape[1]
print(f"✓ Input dimension for neural network: {input_dim}")


# ============================================================================
# SECTION 9: PYTORCH NEURAL NETWORK ARCHITECTURE
# ============================================================================

class DroppedCallClassifier(nn.Module):
    """
    Deep Neural Network for Binary Classification of Dropped Connections.
    
    Architecture:
        Input Layer → Hidden Layer 1 (ReLU) → Hidden Layer 2 (ReLU) → Output Layer
    
    The network learns non-linear patterns in the 5G network data to predict
    whether a call will drop based on signal strength, latency, congestion, etc.
    """
    
    def __init__(self, input_size):
        """
        Initialize the neural network layers.
        
        Args:
            input_size: Number of input features (determined by our pipeline)
        """
        super(DroppedCallClassifier, self).__init__()
        
        # Hidden Layer 1: input_size → 128 neurons
        # This layer learns initial feature combinations
        self.fc1 = nn.Linear(input_size, 128)
        
        # Hidden Layer 2: 128 → 64 neurons
        # This layer learns higher-level abstractions
        self.fc2 = nn.Linear(128, 64)
        
        # Output Layer: 64 → 1 neuron
        # Single output for binary classification (dropped vs not dropped)
        self.fc3 = nn.Linear(64, 1)
        
        # ReLU (Rectified Linear Unit) activation function
        # f(x) = max(0, x) - introduces non-linearity
        self.relu = nn.ReLU()
        
        # Dropout for regularization (prevents overfitting)
        # Randomly drops 30% of neurons during training
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x):
        """
        Forward pass: Define how data flows through the network.
        
        Args:
            x: Input tensor of shape (batch_size, input_size)
        
        Returns:
            Output tensor of shape (batch_size, 1) with raw logits
        """
        # Pass through first hidden layer + ReLU activation
        x = self.relu(self.fc1(x))
        x = self.dropout(x)  # Apply dropout for regularization
        
        # Pass through second hidden layer + ReLU activation
        x = self.relu(self.fc2(x))
        x = self.dropout(x)
        
        # Pass through output layer (no activation here)
        # BCEWithLogitsLoss will apply sigmoid internally
        x = self.fc3(x)
        
        return x

# Instantiate the model
model = DroppedCallClassifier(input_size=input_dim)
print("✓ Neural Network Model created:")
print(model)


# ============================================================================
# SECTION 10: LOSS FUNCTION AND OPTIMIZER
# ============================================================================

# Loss Function: Binary Cross Entropy with Logits
# - Combines Sigmoid activation + Binary Cross Entropy in one operation
# - More numerically stable than applying them separately
# - Measures how well predictions match actual labels
criterion = nn.BCEWithLogitsLoss()

# Optimizer: Adam (Adaptive Moment Estimation)
# - Adaptive learning rate for each parameter
# - Combines benefits of RMSProp and Momentum
# - lr=0.001: Learning rate controls step size in gradient descent
optimizer = optim.Adam(model.parameters(), lr=0.001)

print("✓ Loss function and optimizer configured")


# ============================================================================
# SECTION 11: TRAINING LOOP
# ============================================================================

# Training hyperparameters
num_epochs = 20  # Number of complete passes through the training data
batch_size = 64  # Number of samples processed before updating weights

# Create DataLoader for batch processing
# DataLoader automatically handles shuffling and batching
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

print(f"\n{'='*60}")
print("STARTING TRAINING")
print(f"{'='*60}")

# Switch model to training mode (enables dropout, batch norm, etc.)
model.train()

# Training loop
for epoch in range(num_epochs):
    epoch_loss = 0.0  # Accumulate loss for this epoch
    
    # Iterate through batches
    for batch_X, batch_y in train_loader:
        # STEP 1: Forward Pass
        # Pass input through the network to get predictions
        outputs = model(batch_X)
        
        # STEP 2: Calculate Loss
        # Compare predictions with actual labels
        loss = criterion(outputs, batch_y)
        
        # STEP 3: Backward Pass
        # Compute gradients of loss with respect to model parameters
        optimizer.zero_grad()  # Clear gradients from previous iteration
        loss.backward()        # Backpropagation - compute gradients
        
        # STEP 4: Update Weights
        # Adjust model parameters using computed gradients
        optimizer.step()
        
        # Accumulate loss for monitoring
        epoch_loss += loss.item()
    
    # Calculate average loss for this epoch
    avg_loss = epoch_loss / len(train_loader)
    
    # Print progress every 2 epochs
    if (epoch + 1) % 2 == 0:
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {avg_loss:.4f}")

print(f"{'='*60}")
print("TRAINING COMPLETED")
print(f"{'='*60}\n")


# ============================================================================
# SECTION 12: MODEL EVALUATION
# ============================================================================

# Switch model to evaluation mode (disables dropout, etc.)
model.eval()

# Disable gradient computation for inference (saves memory and computation)
with torch.no_grad():
    # Get predictions on test set
    test_outputs = model(X_test_tensor)
    
    # Apply sigmoid to convert logits to probabilities
    # Then threshold at 0.5 to get binary predictions (0 or 1)
    test_predictions = (torch.sigmoid(test_outputs) > 0.5).float()

# Convert tensors to NumPy for sklearn metrics
y_test_np = y_test_tensor.numpy()
y_pred_np = test_predictions.numpy()

# Calculate accuracy: (number of correct predictions) / (total predictions)
accuracy = accuracy_score(y_test_np, y_pred_np)

# Calculate confusion matrix
# [[TN, FP],
#  [FN, TP]]
# TN: True Negatives (correctly predicted no drop)
# FP: False Positives (predicted drop, but didn't drop)
# FN: False Negatives (predicted no drop, but did drop) - MOST CRITICAL!
# TP: True Positives (correctly predicted drop)
conf_matrix = confusion_matrix(y_test_np, y_pred_np)

print("="*60)
print("MODEL EVALUATION RESULTS")
print("="*60)
print(f"\n📊 Accuracy: {accuracy * 100:.2f}%")
print(f"\n📈 Confusion Matrix:")
print(conf_matrix)
print("\nInterpretation:")
print(f"  True Negatives (TN):  {conf_matrix[0][0]} - Correctly predicted NO drop")
print(f"  False Positives (FP): {conf_matrix[0][1]} - Incorrectly predicted drop")
print(f"  False Negatives (FN): {conf_matrix[1][0]} - Missed actual drops (⚠️ Critical!)")
print(f"  True Positives (TP):  {conf_matrix[1][1]} - Correctly predicted drop")

# Calculate additional metrics
if (conf_matrix[1][1] + conf_matrix[0][1]) > 0:
    precision = conf_matrix[1][1] / (conf_matrix[1][1] + conf_matrix[0][1])
    print(f"\n🎯 Precision: {precision * 100:.2f}% (Of predicted drops, how many were correct?)")

if (conf_matrix[1][1] + conf_matrix[1][0]) > 0:
    recall = conf_matrix[1][1] / (conf_matrix[1][1] + conf_matrix[1][0])
    print(f"🔍 Recall: {recall * 100:.2f}% (Of actual drops, how many did we catch?)")

print("\n" + "="*60)
print("PIPELINE EXECUTION COMPLETE ✓")
print("="*60)




# ============================================================================
# SECTION 13: SAVE ARTIFACTS FOR DEPLOYMENT
# ============================================================================


print("\n" + "="*60)
print("SAVING DEPLOYMENT ARTIFACTS")
print("="*60)

# 1. Save the PyTorch Model
# ---------------------------------------------------------
torch.save(model.state_dict(), "5g_model_weights.pth")
print(f"✓ Saved PyTorch model weights to '5g_model_weights.pth'")

# 2. Extract & Save Preprocessing Metadata
# ---------------------------------------------------------
# We need to extract the "learned" values from the Spark Pipeline
# so we can replicate the math in a simple Python API.

metadata = {
    "numerical_features": numerical_features,
    "categorical_features": categorical_features,
    "mappings": {},  # For StringIndexer (Category -> Index)
    "scaling": {}    # For StandardScaler (Mean, Std)
}

# Iterate through the fitted pipeline stages
for stage in pipeline_model.stages:
    
    # Extract StringIndexer labels (Category -> Index mapping)
    if isinstance(stage, StringIndexerModel):
        # stage.labels gives us ['CategoryA', 'CategoryB', ...]
        # We store inputCol name -> labels list
        input_col = stage.getInputCol()
        metadata["mappings"][input_col] = stage.labels
        
    # Extract StandardScaler statistics (Mean and Std Dev)
    elif isinstance(stage, StandardScalerModel):
        # .toArray() converts Spark DenseVector to Python list
        metadata["scaling"]["mean"] = stage.mean.toArray().tolist()
        metadata["scaling"]["std"] = stage.std.toArray().tolist()

# 3. Save Metadata to JSON
# ---------------------------------------------------------
with open("deployment_metadata.json", "w") as f:
    json.dump(metadata, f, indent=4)

print(f"✓ Saved preprocessing metadata to 'deployment_metadata.json'")
print("  (Contains means, std devs, and category mappings for non-Spark inference)")
# Stop Spark session to free resources
spark.stop()
print("\n✓ Spark session stopped")
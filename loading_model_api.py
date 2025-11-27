# app.py
import torch
import torch.nn as nn
import json
import numpy as np
import pandas as pd
import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel

# ==========================================
# 1. RE-DEFINE THE MODEL ARCHITECTURE
# ==========================================
# (Must match the training script exactly)
class DroppedCallClassifier(nn.Module):
    def __init__(self, input_size):
        super(DroppedCallClassifier, self).__init__()
        self.fc1 = nn.Linear(input_size, 128)
        self.fc2 = nn.Linear(128, 64)
        self.fc3 = nn.Linear(64, 1)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.3)
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x)) # Dropout is disabled in inference
        x = self.fc3(x)
        return x

# ==========================================
# 2. INITIALIZE APP & LOAD ARTIFACTS
# ==========================================
app = FastAPI(title="5G Dropped Call Predictor")

# Load Metadata (use relative paths)
metadata_path = os.path.join(os.path.dirname(__file__), "deployment_metadata.json")
with open(metadata_path, "r") as f:
    META = json.load(f)

# Load Model (use relative paths)
# We determine input size dynamically from the saved scaling stats
input_dim = len(META["scaling"]["mean"]) 
model_path = os.path.join(os.path.dirname(__file__), "5g_model_weights.pth")
model = DroppedCallClassifier(input_dim)
model.load_state_dict(torch.load(model_path))
model.eval() # Set to evaluation mode

print(f"Server Ready: Loaded model with {input_dim} input features")

# ==========================================
# 3. DEFINE INPUT DATA SCHEMA
# ==========================================
class NetworkData(BaseModel):
    # We use a dictionary to allow flexible input, 
    # but in production, you should list all fields explicitly
    data: dict 

# ==========================================
# 4. PREPROCESSING ENGINE (PURE PYTHON)
# ==========================================
def preprocess_input(input_dict):
    """
    Replicates the Spark Pipeline logic using NumPy/Pandas.
    CORRECTED: Matches Spark's 'handleInvalid=keep' vector expansion.
    """
    processed_features = []

    # A. NUMERICAL FEATURES
    # ------------------------------------------------
    num_vals = []
    for col in META["numerical_features"]:
        val = input_dict.get(col, 0)
        num_vals.append(float(val))
    
    # B. CATEGORICAL FEATURES (One-Hot Encoding)
    # ------------------------------------------------
    ohe_vals = []
    for col in META["categorical_features"]:
        raw_val = input_dict.get(col, "Unknown")
        known_labels = META["mappings"].get(col, [])
        
        # Spark Logic Reconciliation:
        # If StringIndexer(handleInvalid="keep") AND OneHotEncoder(handleInvalid="keep")
        # The vector size becomes len(labels) + 1.
        #   - Slots 0 to N-1: Valid known categories
        #   - Slot N (implicit): The StringIndexer's "Unknown" bucket (captured by all-zeros here)
        #   - Slot N+1: The OneHotEncoder's "Invalid" bucket (always 0 in this flow)
        
        vector_size = len(known_labels) + 1
        vec = [0.0] * vector_size
        
        try:
            index = known_labels.index(raw_val)
            # If found, mark that index
            vec[index] = 1.0
        except ValueError:
            # If not found (Unknown):
            # We leave the specific category slots as 0.0.
            # This implicitly maps to the StringIndexer's "Unknown" category.
            pass
        
        ohe_vals.extend(vec)

    # C. ASSEMBLE & SCALE
    # ------------------------------------------------
    full_vector = np.array(num_vals + ohe_vals)
    
    # Debugging: Print shape if it mismatches expectations
    expected_dim = len(META["scaling"]["mean"])
    if len(full_vector) != expected_dim:
        print(f"⚠️ SHAPE MISMATCH: Generated {len(full_vector)}, Expected {expected_dim}")
    
    # Apply Standard Scaling
    means = np.array(META["scaling"]["mean"])
    stds = np.array(META["scaling"]["std"])
    
    # Avoid division by zero
    stds = np.where(stds == 0, 1, stds)
    
    scaled_vector = (full_vector - means) / stds
    return torch.FloatTensor(scaled_vector).unsqueeze(0)
# ==========================================
# 5. PREDICTION ENDPOINT
# ==========================================
@app.post("/predict")
def predict(payload: NetworkData):
    try:
        # 1. Transform data
        input_tensor = preprocess_input(payload.data)
        
        # 2. Run Inference
        with torch.no_grad():
            logit = model(input_tensor)
            prob = torch.sigmoid(logit).item()
            prediction = 1 if prob > 0.5 else 0
            
        return {
            "prediction": "DROPPED" if prediction == 1 else "STABLE",
            "probability": f"{prob:.4f}",
            "risk_level": "High" if prob > 0.7 else "Low"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
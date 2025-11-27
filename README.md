# 5G Network Dropped Connection Prediction

A hybrid big data + deep learning pipeline for predicting dropped 5G network connections. This project demonstrates how to combine **PySpark** for large-scale data processing with **PyTorch** for neural network-based classification.

## 🎯 Project Overview

The system predicts whether a 5G network call will be dropped based on network metrics such as:
- Signal strength and quality
- Latency and jitter
- Download/upload speeds
- Device characteristics (battery, temperature)
- Network conditions (congestion, band, carrier)
- Geographic location

### Architecture

```
Raw Data (5g_network_data.csv)
    ↓
[PySpark ETL Pipeline]
    ├─ StringIndexer (categorical encoding)
    ├─ OneHotEncoder (feature expansion)
    ├─ VectorAssembler (feature combination)
    └─ StandardScaler (normalization)
    ↓
[PyTorch Neural Network]
    ├─ Input Layer: ~100+ features
    ├─ Hidden Layer 1: 128 neurons (ReLU + Dropout)
    ├─ Hidden Layer 2: 64 neurons (ReLU + Dropout)
    └─ Output Layer: 1 neuron (Binary Classification)
    ↓
Model Artifacts (for deployment)
    ├─ 5g_model_weights.pth
    ├─ deployment_metadata.json
    └─ FastAPI inference server
```

## 📁 Project Structure

```
.
├── 5g_call_prediction.py          # Main training pipeline
├── loading_model_api.py            # FastAPI inference server
├── 5g_network_data.csv             # Dataset (input)
├── 5g_model_weights.pth            # Trained model weights (output)
├── deployment_metadata.json        # Preprocessing metadata (output)
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

**Key packages:**
- `pyspark>=3.0.0` - Distributed data processing
- `torch>=1.9.0` - Deep learning framework
- `pandas>=1.0.0` - Data manipulation
- `numpy>=1.19.0` - Numerical computing
- `scikit-learn>=0.24.0` - ML metrics
- `fastapi` - REST API framework (for inference server)
- `py4j` - PySpark Java bridge

### 2. Train the Model

```bash
python 5g_call_prediction.py
```

This script will:
- Load and explore the 5G network dataset
- Clean and prepare data
- Apply PySpark ML transformations (encoding, scaling)
- Split data into train/test sets (80/20)
- Train a PyTorch neural network (20 epochs)
- Evaluate model performance on test set
- Save artifacts for deployment:
  - `5g_model_weights.pth`
  - `deployment_metadata.json`

**Expected Output:**
```
✓ All libraries imported successfully
✓ Spark Session created: 3.x.x
✓ Dataset loaded: XXXX rows, XX columns
✓ Data split completed:
  - Training set: XXXX samples
  - Test set: XXX samples
✓ Neural Network Model created
[Training epochs...]
✓ Accuracy: XX.XX%
📈 Confusion Matrix:
   [[TN, FP],
    [FN, TP]]
```

### 3. Run the Inference API

```bash
# Terminal 1: Start the FastAPI server
python -m uvicorn loading_model_api:app --reload --port 8000

# Terminal 2: Make predictions
curl -X POST "http://localhost:8000/predict" \
  -H "Content-Type: application/json" \
  -d '{
    "data": {
      "Signal Strength (dBm)": -75,
      "Download Speed (Mbps)": 500,
      "Upload Speed (Mbps)": 100,
      "Latency (ms)": 20,
      "Jitter (ms)": 5,
      "Battery Level (%)": 85,
      "Temperature (°C)": 35,
      "Connected Duration (min)": 15,
      "Handover Count": 2,
      "Data Usage (MB)": 250,
      "Ping to Google (ms)": 25,
      "Location": "New York",
      "Network Type": "5G SA",
      "Device Model": "iPhone 13",
      "Carrier": "Verizon",
      "Band": "n78",
      "Network Congestion Level": "Medium",
      "VoNR Enabled": "true"
    }
  }'
```

**Example Response:**
```json
{
  "prediction": "STABLE",
  "probability": "0.1234",
  "risk_level": "Low"
}
```

## 📊 Data Format

### Input Dataset: `5g_network_data.csv`

| Column | Type | Example |
|--------|------|---------|
| Signal Strength (dBm) | numeric | -80 |
| Download Speed (Mbps) | numeric | 450 |
| Upload Speed (Mbps) | numeric | 95 |
| Latency (ms) | numeric | 15 |
| Jitter (ms) | numeric | 3 |
| Battery Level (%) | numeric | 90 |
| Temperature (°C) | numeric | 32 |
| Connected Duration (min) | numeric | 25 |
| Handover Count | numeric | 1 |
| Data Usage (MB) | numeric | 500 |
| Ping to Google (ms) | numeric | 20 |
| Location | categorical | "New York" |
| Network Type | categorical | "5G SA" |
| Device Model | categorical | "iPhone 13" |
| Carrier | categorical | "Verizon" |
| Band | categorical | "n78" |
| Network Congestion Level | categorical | "High" |
| VoNR Enabled | boolean | "true" |
| **Dropped Connection** | **target** | **"true" / "false"** |

## 🔧 Model Details

### Neural Network Architecture

```
Input: 100+ features (after encoding)
  ↓
[Dense: 100+ → 128]
  ↓ ReLU + Dropout(0.3)
  ↓
[Dense: 128 → 64]
  ↓ ReLU + Dropout(0.3)
  ↓
[Dense: 64 → 1]
  ↓ Sigmoid (for probability)
  ↓
Output: P(dropped) ∈ [0, 1]
```

### Feature Preprocessing

1. **Numerical Features (12 features):**
   - Applied StandardScaler (z-score normalization)
   - Mean: 0, Std Dev: 1

2. **Categorical Features (6 features):**
   - StringIndexer: Convert categories to indices
   - OneHotEncoder: Expand to binary vectors
   - Handled unknown values gracefully

3. **Feature Assembly:**
   - Concatenated all numerical + encoded categorical features
   - Scaled to unit variance

### Training Configuration

| Parameter | Value |
|-----------|-------|
| Optimizer | Adam (lr=0.001) |
| Loss Function | BCEWithLogitsLoss |
| Epochs | 20 |
| Batch Size | 64 |
| Train/Test Split | 80/20 |
| Dropout | 0.3 |

### Evaluation Metrics

The model outputs:
- **Accuracy:** % of correct predictions
- **Precision:** Of predicted drops, how many were actual
- **Recall:** Of actual drops, how many were caught
- **Confusion Matrix:** TP, TN, FP, FN breakdown

## 📦 Deployment Artifacts

After training, two files are generated:

### `5g_model_weights.pth`
Binary file containing learned neural network parameters. Used by the inference server to make predictions.

### `deployment_metadata.json`
```json
{
  "numerical_features": [...],
  "categorical_features": [...],
  "mappings": {
    "Location": ["New York", "Los Angeles", ...],
    "Network Type": ["5G SA", "5G NSA", ...],
    ...
  },
  "scaling": {
    "mean": [value1, value2, ...],
    "std": [value1, value2, ...]
  }
}
```

Used for preprocessing input data in the inference API without requiring Spark.

## 🔌 API Endpoints

### POST `/predict`

**Request:**
```json
{
  "data": {
    "Signal Strength (dBm)": -75,
    "Download Speed (Mbps)": 500,
    ...
  }
}
```

**Response:**
```json
{
  "prediction": "DROPPED|STABLE",
  "probability": "0.xxxx",
  "risk_level": "High|Low"
}
```

- **prediction:** Binary classification (DROPPED or STABLE)
- **probability:** Confidence score (0.0 to 1.0)
- **risk_level:** Qualitative risk (High if prob > 0.7, else Low)

## 📈 Performance Considerations

### Training
- **PySpark Configuration:** 4GB driver memory
- **Batch Processing:** 64 samples per batch
- **Typical Training Time:** 2-5 minutes (depends on dataset size)

### Inference
- **Model Size:** ~100 KB (weights only)
- **Latency:** <10ms per prediction
- **Throughput:** ~100+ predictions/second

## 🛠️ Troubleshooting

### Issue: "Java gateway process exited before answering Popen call"
**Solution:** Ensure Java is installed and `JAVA_HOME` environment variable is set.

### Issue: Shape mismatch error in preprocessing
**Solution:** Verify that input features match the training schema. Check `deployment_metadata.json` for expected feature names.

### Issue: Model accuracy is low
**Solutions:**
- Check for data quality issues
- Verify categorical features map correctly to training data
- Retrain with more epochs or adjusted hyperparameters
- Analyze feature importance to identify weak signals

## 📝 Files Generated After Training

```
5g_model_weights.pth          # 100+ KB
deployment_metadata.json      # 10-50 KB
```

These files are required to run the inference API.

## 🔗 Requirements

- Python 3.8+
- Java 8+ (for PySpark)
- 4GB+ RAM recommended
- ~500MB disk space for dependencies

## 📚 References

- [PySpark Documentation](https://spark.apache.org/docs/latest/api/python/)
- [PyTorch Documentation](https://pytorch.org/docs/)
- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [scikit-learn Metrics](https://scikit-learn.org/stable/modules/model_evaluation.html)

## 📄 License

This project is provided as-is for educational and research purposes.

---

**Last Updated:** November 2025

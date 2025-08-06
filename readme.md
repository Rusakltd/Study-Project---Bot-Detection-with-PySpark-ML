# Bot Detection with PySpark ML

A practical machine learning project for detecting bot sessions in user activity data using **Apache Spark MLlib**.  
Implements both **model training with hyperparameter tuning** and **model inference**, following production-ready design patterns.

---

## 📁 Project Structure

```bash
.
├── PySparkMLFit.py         # Train model and save it
├── PySparkMLPredict.py     # Load model and generate predictions
├── session-stat.parquet    # Input dataset (training)
├── test.parquet            # Test dataset
├── spark_ml_model/         # Saved model path (generated after training)
└── result/                 # Output predictions (generated after inference)
```

## 🧠 Task Overview

The project is divided into two main tasks:

1. Model Training (PySparkMLFit.py)
	•	Loads a dataset of user sessions
	•	Preprocesses numerical and categorical features
	•	Trains a Random Forest classifier using CrossValidator
	•	Performs hyperparameter tuning on:
	•	maxDepth (3, 5, 7)
	•	numTrees (20, 50)
	•	Selects the best model based on F1-score
	•	Saves the trained pipeline model

2. Model Inference (PySparkMLPredict.py)
	•	Loads saved model
	•	Applies it to a new test dataset
	•	Saves predictions as a Parquet file with only two columns:
session_id, prediction


|**Column Name**|**Description**|
|---|---|
|session_id|Unique session identifier|
|user_type|User type: authorized or guest|
|duration|Session length in seconds|
|platform|Platform: web, ios, or android|
|item_info_events|Number of product info view events|
|select_item_events|Number of product selection events|
|make_order_events|Number of product order events|
|events_per_min|Avg events per minute in the session|
|is_bot|Label: 1 for bot, 0 for real user|


## How to Run

**1. Train the Model**
```bash
python PySparkMLFit.py \
  --data_path=session-stat.parquet \
  --model_path=spark_ml_model
```

**2. Apply the Model**
```bash
python PySparkMLPredict.py \
  --data_path=test.parquet \
  --model_path=spark_ml_model \
  --result_path=result
```

## Technologies Used
- Apache Spark 3.x
- PySpark MLlib
- Parquet I/O
- RandomForestClassifier
- CrossValidator + ParamGridBuilder
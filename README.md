# Gestational Diabetes Mellitus (GDM) Prediction Model

This project contains a machine learning model to predict Gestational Diabetes Mellitus (GDM) based on patient parameters.

## Model Overview

The model uses a **Random Forest Classifier** and achieves:
- **Accuracy**: 97.16%
- **F1-Score**: 96.36%
- **AUC-ROC**: 99.81%

## Input Parameters

The model uses the following 10 input features:

1. **OGTT** (Oral Glucose Tolerance Test) - float
2. **BMI** (Body Mass Index) - float
3. **Sys BP** (Systolic Blood Pressure) - float
4. **Dia BP** (Diastolic Blood Pressure) - int
5. **Family History** - int (0 or 1)
6. **PCOS** (Polycystic Ovary Syndrome) - int (0 or 1)
7. **Prediabetes** - int (0 or 1)
8. **Haemoglobin** - float
9. **Sedentary Lifestyle** - int (0 or 1)
10. **Age** - int (years)

## Output

The model predicts:
- **GDM** (Gestational Diabetes Mellitus) - Class 1
- **Non-GDM** - Class 0

## Files

- `gdm_prediction_model.py` - Main script to train the model
- `predict_gdm.py` - Script to make predictions on new data
- `gdm_model.pkl` - Trained Random Forest model
- `scaler.pkl` - Feature scaler
- `imputer_numerical.pkl` - Numerical feature imputer
- `imputer_categorical.pkl` - Categorical feature imputer
- `confusion_matrix.png` - Confusion matrix visualization
- `roc_curve.png` - ROC curve visualization
- `model_comparison.png` - Model performance comparison
- `feature_importance.png` - Feature importance plot

## Installation

1. Create a virtual environment (if not already created):
```bash
python3 -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

2. Install required packages:
```bash
pip install pandas openpyxl scikit-learn numpy matplotlib seaborn joblib
```

## Usage

### Training the Model

Run the training script:
```bash
python gdm_prediction_model.py
```

This will:
- Load the datmaset from `Gestational Dat Set.xlsx`
- Train multiple models and select the best one
- Save the trained model and preprocessors
- Generate evaluation metrics and visualizations

### Making Predictions

#### Single Prediction (Python)

```python
from predict_gdm import predict_gdm

# Example patient data
result = predict_gdm(
    ogtt=140.0,           # OGTT value
    bmi=28.5,             # BMI
    sys_bp=130.0,         # Systolic BP
    dia_bp=85,            # Diastolic BP
    family_history=1,      # 1 = Yes, 0 = No
    pcos=1,               # 1 = Yes, 0 = No
    prediabetes=1,        # 1 = Yes, 0 = No
    haemoglobin=12.5,     # Haemoglobin level
    sedentary_lifestyle=1, # 1 = Yes, 0 = No
    age=32                # Age in years
)

print(f"Prediction: {result['prediction']}")
print(f"Probability of GDM: {result['probability_gdm']:.2%}")
print(f"Confidence: {result['confidence']}")
```

#### Batch Prediction from CSV

Create a CSV file with the following columns:
- OGTT, BMI, Sys BP, Dia BP, Family History, PCOS, Prediabetes, Haemoglobin, Sedentary Lifestyle, Age

Then run:
```bash
python predict_gdm.py your_data.csv
```

This will create a new file `your_data_predictions.csv` with predictions added.

## Model Performance

### Confusion Matrix (Test Set)
- True Negatives (Non-GDM correctly predicted): 420
- False Positives: 11
- False Negatives: 9
- True Positives (GDM correctly predicted): 265

### Feature Importance

The most important features for prediction are:
1. OGTT (39.3%)
2. BMI (21.4%)
3. Prediabetes (12.8%)
4. Diastolic BP (9.7%)
5. PCOS (5.8%)

## Model Details

- **Algorithm**: Random Forest Classifier
- **Number of Trees**: 100
- **Training Samples**: 2,820
- **Test Samples**: 705
- **Cross-Validation**: 5-fold stratified

## Data Preprocessing

- Missing values are imputed using:
  - Median imputation for numerical features
  - Most frequent imputation for categorical features
- Features are standardized using StandardScaler
- Data is stratified split (80% train, 20% test)

## Notes

- The model handles missing values automatically
- All features are scaled before prediction
- The model outputs both class prediction and probability scores
- Confidence levels: High (>80%), Medium (60-80%), Low (<60%)

## License

This model is for research/educational purposes. Please consult healthcare professionals for medical decisions.


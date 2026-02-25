"""
Gestational Diabetes Mellitus (GDM) Prediction Model
Using specified input parameters to predict GDM/Non-GDM
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
import warnings
warnings.filterwarnings('ignore')

# Load the dataset
print("Loading dataset...")
df = pd.read_excel('Gestational Dat Set.xlsx')

# Map column names to user-specified input parameters
# Input parameters: OGTT, BMI, BLOOD PRESSURE, FAMILY HISTORY, PCOS, PREDIABETES, HAEMOGLOBIN, SEDENTARY LIFESTYLE, AGE
feature_mapping = {
    'OGTT': 'OGTT',
    'BMI': 'BMI',
    'BLOOD_PRESSURE_SYS': 'Sys BP',  # Systolic BP
    'BLOOD_PRESSURE_DIA': 'Dia BP',  # Diastolic BP
    'FAMILY_HISTORY': 'Family History',
    'PCOS': 'PCOS',
    'PREDIABETES': 'Prediab etes',
    'HAEMOGLOBIN': 'Hemogl obin',
    'SEDENTARY_LIFESTYLE': 'Sedent ary Lifestyl e',
    'AGE': 'Age'
}

# Extract features
X = df[[
    'OGTT', 'BMI', 'Sys BP', 'Dia BP', 'Family History', 
    'PCOS', 'Prediab etes', 'Hemogl obin', 'Sedent ary Lifestyl e', 'Age'
]].copy()

# Target variable
y = df['Class Label( GDM /\nNon GDM)'].copy()

print(f"\nDataset shape: {df.shape}")
print(f"Features shape: {X.shape}")
print(f"\nTarget distribution:")
print(y.value_counts())
print(f"\nMissing values in features:")
print(X.isnull().sum())

# Handle missing values
print("\nHandling missing values...")
# For numerical features, use median imputation
numerical_features = ['OGTT', 'BMI', 'Sys BP', 'Dia BP', 'Hemogl obin', 'Age']
categorical_features = ['Family History', 'PCOS', 'Prediab etes', 'Sedent ary Lifestyl e']

# Impute numerical features
imputer_num = SimpleImputer(strategy='median')
X[numerical_features] = imputer_num.fit_transform(X[numerical_features])

# Impute categorical features (though they seem to have no missing values)
imputer_cat = SimpleImputer(strategy='most_frequent')
X[categorical_features] = imputer_cat.fit_transform(X[categorical_features])

print("Missing values after imputation:")
print(X.isnull().sum().sum())

# Split the data
print("\nSplitting data into train and test sets...")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"Training set: {X_train.shape[0]} samples")
print(f"Test set: {X_test.shape[0]} samples")

# Scale the features
print("\nScaling features...")
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Convert back to DataFrame for better feature names
X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)

# Define models to test
models = {
    'Logistic Regression': LogisticRegression(random_state=42, max_iter=1000),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, random_state=42),
    'SVM': SVC(probability=True, random_state=42)
}

# Train and evaluate models
print("\n" + "="*60)
print("Training and evaluating models...")
print("="*60)

results = {}
best_model = None
best_score = 0
best_model_name = None

for name, model in models.items():
    print(f"\n{name}:")
    print("-" * 40)
    
    # Train model
    model.fit(X_train_scaled, y_train)
    
    # Predictions
    y_pred = model.predict(X_test_scaled)
    y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_pred_proba)
    
    # Cross-validation
    cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=5, scoring='accuracy')
    
    results[name] = {
        'model': model,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'auc': auc,
        'cv_mean': cv_scores.mean(),
        'cv_std': cv_scores.std()
    }
    
    print(f"  Accuracy:  {accuracy:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall:    {recall:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  AUC-ROC:   {auc:.4f}")
    print(f"  CV Accuracy: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
    
    # Track best model
    if f1 > best_score:
        best_score = f1
        best_model = model
        best_model_name = name

print("\n" + "="*60)
print(f"Best Model: {best_model_name} (F1-Score: {best_score:.4f})")
print("="*60)

# Detailed evaluation of best model
print(f"\nDetailed evaluation of {best_model_name}:")
print("-" * 60)
y_pred_best = best_model.predict(X_test_scaled)
y_pred_proba_best = best_model.predict_proba(X_test_scaled)[:, 1]

print("\nConfusion Matrix:")
cm = confusion_matrix(y_test, y_pred_best)
print(cm)

print("\nClassification Report:")
print(classification_report(y_test, y_pred_best, target_names=['Non-GDM', 'GDM']))

# Feature importance (if available)
if hasattr(best_model, 'feature_importances_'):
    print("\nFeature Importance:")
    feature_importance = pd.DataFrame({
        'Feature': X_train.columns,
        'Importance': best_model.feature_importances_
    }).sort_values('Importance', ascending=False)
    print(feature_importance.to_string(index=False))

# Save the best model and preprocessors
print("\nSaving model and preprocessors...")
joblib.dump(best_model, 'gdm_model.pkl')
joblib.dump(scaler, 'scaler.pkl')
joblib.dump(imputer_num, 'imputer_numerical.pkl')
joblib.dump(imputer_cat, 'imputer_categorical.pkl')

print("Model saved as 'gdm_model.pkl'")
print("Scaler saved as 'scaler.pkl'")
print("Imputers saved as 'imputer_numerical.pkl' and 'imputer_categorical.pkl'")

# Create visualizations
print("\nGenerating visualizations...")

# 1. Confusion Matrix Heatmap
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
            xticklabels=['Non-GDM', 'GDM'], 
            yticklabels=['Non-GDM', 'GDM'])
plt.title(f'Confusion Matrix - {best_model_name}')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
print("Saved: confusion_matrix.png")

# 2. ROC Curve
plt.figure(figsize=(8, 6))
fpr, tpr, _ = roc_curve(y_test, y_pred_proba_best)
plt.plot(fpr, tpr, label=f'{best_model_name} (AUC = {results[best_model_name]["auc"]:.4f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('ROC Curve')
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('roc_curve.png', dpi=300, bbox_inches='tight')
print("Saved: roc_curve.png")

# 3. Model Comparison
plt.figure(figsize=(10, 6))
model_names = list(results.keys())
metrics = ['accuracy', 'precision', 'recall', 'f1', 'auc']
x = np.arange(len(model_names))
width = 0.15

for i, metric in enumerate(metrics):
    values = [results[name][metric] for name in model_names]
    plt.bar(x + i*width, values, width, label=metric.replace('_', ' ').title())

plt.xlabel('Models')
plt.ylabel('Score')
plt.title('Model Comparison - Performance Metrics')
plt.xticks(x + width*2, model_names, rotation=15, ha='right')
plt.legend()
plt.grid(True, alpha=0.3, axis='y')
plt.tight_layout()
plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
print("Saved: model_comparison.png")

# 4. Feature Importance (if tree-based model)
if hasattr(best_model, 'feature_importances_'):
    plt.figure(figsize=(10, 6))
    feature_importance_sorted = feature_importance.sort_values('Importance', ascending=True)
    plt.barh(feature_importance_sorted['Feature'], feature_importance_sorted['Importance'])
    plt.xlabel('Importance')
    plt.title(f'Feature Importance - {best_model_name}')
    plt.tight_layout()
    plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
    print("Saved: feature_importance.png")

print("\n" + "="*60)
print("Model training and evaluation completed!")
print("="*60)

# Print summary
print("\nSUMMARY:")
print(f"Best Model: {best_model_name}")
print(f"Test Accuracy: {results[best_model_name]['accuracy']:.4f}")
print(f"Test F1-Score: {results[best_model_name]['f1']:.4f}")
print(f"Test AUC-ROC: {results[best_model_name]['auc']:.4f}")
print(f"\nInput Features Used:")
for i, feature in enumerate(X.columns, 1):
    print(f"  {i}. {feature}")
print(f"\nOutput: GDM/Non-GDM (0=Non-GDM, 1=GDM)")
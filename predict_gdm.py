"""
GDM Prediction Script
Use this script to predict GDM/Non-GDM for new patients
"""

import pandas as pd
import numpy as np
import joblib
import sys

def predict_gdm(ogtt, bmi, sys_bp, dia_bp, family_history, pcos, prediabetes, 
                haemoglobin, sedentary_lifestyle, age):
    """
    Predict GDM/Non-GDM for a patient
    
    Parameters:
    -----------
    ogtt : float
        Oral Glucose Tolerance Test value
    bmi : float
        Body Mass Index
    sys_bp : float
        Systolic Blood Pressure
    dia_bp : int
        Diastolic Blood Pressure
    family_history : int
        Family History (0 or 1)
    pcos : int
        PCOS (0 or 1)
    prediabetes : int
        Prediabetes (0 or 1)
    haemoglobin : float
        Haemoglobin level
    sedentary_lifestyle : int
        Sedentary Lifestyle (0 or 1)
    age : int
        Age in years
    
    Returns:
    --------
    dict : Prediction results with probability
    """
    
    # Load the model and preprocessors
    try:
        model = joblib.load('gdm_model.pkl')
        scaler = joblib.load('scaler.pkl')
        imputer_num = joblib.load('imputer_numerical.pkl')
        imputer_cat = joblib.load('imputer_categorical.pkl')
    except FileNotFoundError as e:
        print(f"Error: Model files not found. Please run gdm_prediction_model.py first.")
        print(f"Missing file: {e}")
        return None
    
    # Create feature array
    features = np.array([[
        ogtt, bmi, sys_bp, dia_bp, family_history, 
        pcos, prediabetes, haemoglobin, sedentary_lifestyle, age
    ]])
    
    # Create DataFrame with proper column names
    feature_names = [
        'OGTT', 'BMI', 'Sys BP', 'Dia BP', 'Family History',
        'PCOS', 'Prediab etes', 'Hemogl obin', 'Sedent ary Lifestyl e', 'Age'
    ]
    df = pd.DataFrame(features, columns=feature_names)
    
    # Handle missing values (if any)
    numerical_features = ['OGTT', 'BMI', 'Sys BP', 'Dia BP', 'Hemogl obin', 'Age']
    categorical_features = ['Family History', 'PCOS', 'Prediab etes', 'Sedent ary Lifestyl e']
    
    df[numerical_features] = imputer_num.transform(df[numerical_features])
    df[categorical_features] = imputer_cat.transform(df[categorical_features])
    
    # Scale features
    df_scaled = scaler.transform(df)
    df_scaled = pd.DataFrame(df_scaled, columns=feature_names)
    
    # Make prediction
    prediction = model.predict(df_scaled)[0]
    probability = model.predict_proba(df_scaled)[0]
    
    # Return results
    result = {
        'prediction': 'GDM' if prediction == 1 else 'Non-GDM',
        'probability_gdm': float(probability[1]),
        'probability_non_gdm': float(probability[0]),
        'confidence': 'High' if max(probability) > 0.8 else 'Medium' if max(probability) > 0.6 else 'Low'
    }
    
    return result


def predict_from_csv(csv_file):
    """
    Predict GDM for multiple patients from a CSV file
    
    CSV file should have columns:
    OGTT, BMI, Sys BP, Dia BP, Family History, PCOS, Prediabetes, 
    Haemoglobin, Sedentary Lifestyle, Age
    """
    try:
        df = pd.read_csv(csv_file)
        
        # Check required columns
        required_cols = ['OGTT', 'BMI', 'Sys BP', 'Dia BP', 'Family History', 
                        'PCOS', 'Prediabetes', 'Haemoglobin', 'Sedentary Lifestyle', 'Age']
        
        missing_cols = [col for col in required_cols if col not in df.columns]
        if missing_cols:
            print(f"Error: Missing columns in CSV: {missing_cols}")
            return None
        
        # Make predictions
        predictions = []
        for idx, row in df.iterrows():
            result = predict_gdm(
                row['OGTT'], row['BMI'], row['Sys BP'], row['Dia BP'],
                row['Family History'], row['PCOS'], row['Prediabetes'],
                row['Haemoglobin'], row['Sedentary Lifestyle'], row['Age']
            )
            if result:
                predictions.append(result)
        
        # Add predictions to dataframe
        df['Prediction'] = [p['prediction'] for p in predictions]
        df['Probability_GDM'] = [p['probability_gdm'] for p in predictions]
        df['Probability_Non_GDM'] = [p['probability_non_gdm'] for p in predictions]
        df['Confidence'] = [p['confidence'] for p in predictions]
        
        return df
        
    except Exception as e:
        print(f"Error reading CSV file: {e}")
        return None


if __name__ == "__main__":
    if len(sys.argv) > 1:
        # CSV file mode
        csv_file = sys.argv[1]
        print(f"Predicting from CSV file: {csv_file}")
        results = predict_from_csv(csv_file)
        if results is not None:
            output_file = csv_file.replace('.csv', '_predictions.csv')
            results.to_csv(output_file, index=False)
            print(f"\nPredictions saved to: {output_file}")
            print(f"\nSummary:")
            print(results['Prediction'].value_counts())
    else:
        # Interactive mode - example prediction
        print("GDM Prediction - Example")
        print("=" * 50)
        
        # Example patient data
        result = predict_gdm(
            ogtt=140.0,
            bmi=28.5,
            sys_bp=130.0,
            dia_bp=85,
            family_history=1,
            pcos=1,
            prediabetes=1,
            haemoglobin=12.5,
            sedentary_lifestyle=1,
            age=32
        )
        
        if result:
            print(f"\nPrediction: {result['prediction']}")
            print(f"Probability of GDM: {result['probability_gdm']:.2%}")
            print(f"Probability of Non-GDM: {result['probability_non_gdm']:.2%}")
            print(f"Confidence: {result['confidence']}")
            
            print("\n" + "=" * 50)
            print("\nTo use this script:")
            print("1. Single prediction: Call predict_gdm() with patient parameters")
            print("2. Batch prediction: python predict_gdm.py your_data.csv")
            print("\nExample:")
            print("  result = predict_gdm(140, 28.5, 130, 85, 1, 1, 1, 12.5, 1, 32)")


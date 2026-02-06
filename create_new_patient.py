#!/usr/bin/env python3
"""
Script to create new patient data for chemotherapy response prediction.
"""

import pandas as pd
import numpy as np
import random
from datetime import datetime

def load_selected_features():
    """Load the list of selected gene features from the model."""
    try:
        import joblib
        features = joblib.load('models/selected_features.pkl')
        return features
    except:
        # If model features not available, use sample features
        return [f'GENE_{i}' for i in range(1, 51)]  # Fallback to 50 genes

def generate_patient_data(num_patients=1, method='random'):
    """
    Generate new patient data.
    
    Args:
        num_patients: Number of patients to generate
        method: 'random' for random values, 'template' for template-based
    """
    features = load_selected_features()
    
    patients_data = []
    
    for i in range(num_patients):
        patient_id = f"PT{1002 + i}"  # Start from PT1002
        
        if method == 'random':
            # Generate random gene expression values (normalized)
            gene_values = [round(random.uniform(-2, 2), 4) for _ in features]
        elif method == 'template':
            # Generate based on typical patterns
            gene_values = []
            for _ in features:
                # Simulate realistic gene expression distribution
                value = np.random.normal(0, 1)  # Normal distribution
                gene_values.append(round(np.clip(value, -3, 3), 4))
        
        # Create patient dictionary
        patient_dict = {'patient_id': patient_id}
        patient_dict.update(dict(zip(features, gene_values)))
        patients_data.append(patient_dict)
    
    return pd.DataFrame(patients_data)

def create_custom_patient(manual_values=None):
    """
    Create a patient with manually specified values.
    
    Args:
        manual_values: Dictionary of gene_name: value pairs
    """
    features = load_selected_features()
    
    # Start with patient_id
    patient_data = {'patient_id': f'PT{datetime.now().strftime("%Y%m%d%H%M%S")}'}
    
    # Add gene values
    for feature in features:
        if manual_values and feature in manual_values:
            patient_data[feature] = manual_values[feature]
        else:
            # Fill missing with 0 (mean)
            patient_data[feature] = 0.0
    
    return pd.DataFrame([patient_data])

def main():
    """Main function to demonstrate patient data creation."""
    print("=" * 60)
    print("NEW PATIENT DATA CREATION TOOL")
    print("=" * 60)
    
    # Method 1: Generate random patients
    print("\n1. Generating random patient data...")
    random_patients = generate_patient_data(num_patients=3, method='random')
    random_patients.to_csv('new_random_patients.csv', index=False)
    print(f"Created {len(random_patients)} random patients in 'new_random_patients.csv'")
    
    # Method 2: Generate template-based patients
    print("\n2. Generating template-based patient data...")
    template_patients = generate_patient_data(num_patients=2, method='template')
    template_patients.to_csv('new_template_patients.csv', index=False)
    print(f"Created {len(template_patients)} template-based patients in 'new_template_patients.csv'")
    
    # Method 3: Create custom patient
    print("\n3. Creating custom patient with specific values...")
    custom_values = {
        'GENE_1': 1.5,   # High expression
        'GENE_2': -1.2,  # Low expression
        'GENE_3': 0.8,   # Moderate expression
    }
    custom_patient = create_custom_patient(manual_values=custom_values)
    custom_patient.to_csv('new_custom_patient.csv', index=False)
    print(f"Created custom patient in 'new_custom_patient.csv'")
    
    # Display sample
    print("\n" + "=" * 60)
    print("SAMPLE PATIENT DATA:")
    print("=" * 60)
    print(random_patients.head(2).to_string(index=False))
    
    print("\n" + "=" * 60)
    print("NEXT STEPS:")
    print("=" * 60)
    print("1. Review the generated CSV files")
    print("2. Modify values if needed")
    print("3. Run prediction with:")
    print("   python predict_chemo_response.py --input new_random_patients.csv --output new_predictions.csv")

if __name__ == "__main__":
    main()

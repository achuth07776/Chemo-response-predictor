#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Run Sample Prediction

This script creates a sample patient file and runs the prediction.
"""

import os
import pandas as pd
import numpy as np

def create_sample_patient():
    """Create a sample patient CSV file with random gene expression values."""
    print("Creating sample patient data...")
    
    # Create sample data with 500 gene features
    sample_data = {
        'patient_id': ['sample_patient_1'],
        **{f'gene_{i}': np.random.uniform(0, 1) for i in range(1, 501)}
    }
    
    # Convert to DataFrame and save
    df = pd.DataFrame(sample_data)
    output_file = 'sample_patient.csv'
    df.to_csv(output_file, index=False)
    print(f"Sample patient data saved to {output_file}")
    return output_file

def run_prediction(input_file):
    """Run the prediction script with the given input file."""
    print("\nRunning prediction...")
    os.system(f'python predict_chemo_response.py --input {input_file}')

def main():
    # Create sample patient data
    sample_file = create_sample_patient()
    
    # Run prediction
    run_prediction(sample_file)
    
    print("\nPrediction complete! Check 'predictions.csv' for results.")

if __name__ == "__main__":
    main()

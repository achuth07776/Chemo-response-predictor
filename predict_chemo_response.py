#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Chemotherapy Response Prediction Script

This script loads a trained model and makes predictions on new patient data.
"""

import os
import sys
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
import argparse

def load_model_and_features():
    """Load the trained model and feature names."""
    try:
        # Load the model
        model_path = os.path.join('models', 'best_random_forest_model.pkl')
        model = joblib.load(model_path)
        
        # Get feature names from the model if possible
        if hasattr(model, 'feature_names_in_'):
            feature_names = model.feature_names_in_
        else:
            # Try to load from a saved file if available
            try:
                with open(os.path.join('models', 'feature_names.json'), 'r') as f:
                    import json
                    feature_names = json.load(f)
            except:
                print("Warning: Could not load feature names. Using default numbering.")
                feature_names = [f"feature_{i}" for i in range(500)]  # Default to 500 features
        
        return model, feature_names
    
    except Exception as e:
        print(f"Error loading model: {e}")
        sys.exit(1)

def preprocess_data(input_data, feature_names):
    """Preprocess the input data to match the training format."""
    try:
        # Ensure all required features are present
        missing_features = set(feature_names) - set(input_data.columns)
        if missing_features:
            print(f"Warning: Missing {len(missing_features)} features. Filling with zeros.")
            for feature in missing_features:
                input_data[feature] = 0
        
        # Select only the features used in training
        X = input_data[feature_names]
        
        # Convert to numeric, coercing errors to NaN
        X = X.apply(pd.to_numeric, errors='coerce')
        
        # Fill any remaining NaNs with column means
        X = X.fillna(X.mean())
        
        return X
    
    except Exception as e:
        print(f"Error preprocessing data: {e}")
        sys.exit(1)

def main():
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Predict chemotherapy response for breast cancer patients.')
    parser.add_argument('--input', type=str, required=True, help='Path to input CSV file')
    parser.add_argument('--output', type=str, default='predictions.csv', help='Output file path (default: predictions.csv)')
    args = parser.parse_args()
    
    print("Loading model and features...")
    model, feature_names = load_model_and_features()
    
    print(f"Loading input data from {args.input}...")
    try:
        input_data = pd.read_csv(args.input)
    except Exception as e:
        print(f"Error loading input file: {e}")
        sys.exit(1)
    
    print("Preprocessing data...")
    X = preprocess_data(input_data, feature_names)
    
    print("Making predictions...")
    try:
        # Get probabilities for both classes
        probabilities = model.predict_proba(X)
        predictions = model.predict(X)
        
        # Create results DataFrame
        results = input_data.copy()
        results['predicted_class'] = predictions
        results['probability_sensitive'] = probabilities[:, 0]
        results['probability_resistant'] = probabilities[:, 1]
        
        # Add interpretation
        results['prediction'] = results['predicted_class'].map({0: 'Sensitive', 1: 'Resistant'})
        
        # Save results
        results.to_csv(args.output, index=False)
        print(f"Predictions saved to {args.output}")
        
        # Print summary
        print("\nPrediction Summary:")
        print(f"Total patients: {len(results)}")
        print(f"Predicted Sensitive (0): {(results['predicted_class'] == 0).sum()}")
        print(f"Predicted Resistant (1): {(results['predicted_class'] == 1).sum()}")
        
    except Exception as e:
        print(f"Error making predictions: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()

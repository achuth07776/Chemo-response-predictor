#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Breast Cancer Chemotherapy Response Prediction
Predicts chemotherapy response in ER+ breast cancer patients using gene expression data.
"""

# ===============================
# IMPORTS
# ===============================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import joblib
from datetime import datetime

# Machine Learning
from sklearn.feature_selection import SelectKBest, f_classif, mutual_info_classif, VarianceThreshold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, 
    roc_auc_score, 
    confusion_matrix, 
    classification_report,
    roc_curve,
    auc
)
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# ===============================
# HELPER FUNCTIONS
# ===============================

def load_data(filepath):
    """Load and preprocess the dataset."""
    print(f"Loading data from {filepath}...")
    data = pd.read_csv(filepath)
    
    # Extract target variable and ensure it's numeric
    y = pd.to_numeric(data["chemo_response"], errors='coerce')
    if y.isna().any():
        print("Warning: Some target values could not be converted to numeric.")
        y = y.fillna(0)  # Replace non-numeric values with 0 (sensitive)
    
    # Drop non-feature columns
    X = data.drop(
        columns=["chemo_response"],
        errors="ignore"
    )
    
    # Convert all feature columns to numeric, coercing errors to NaN
    for col in X.columns:
        X[col] = pd.to_numeric(X[col], errors='coerce')
    
    # Drop any columns that couldn't be converted to numeric
    X = X.select_dtypes(include=[np.number])
    
    # Fill NaN values with the mean of each column
    X = X.fillna(X.mean())
    
    print(f"Loaded {X.shape[0]} samples with {X.shape[1]} features")
    print(f"Class distribution (0=sensitive, 1=resistant):\n{y.value_counts(normalize=True)}\n")
    
    return X, y

def select_features(X, y, n_features=500):
    """Select top n features using advanced feature selection methods."""
    print(f"Selecting top {n_features} features using advanced methods...")
    
    # First, remove low variance features
    var_threshold = 0.01
    var_selector = VarianceThreshold(threshold=var_threshold)
    X_high_var = var_selector.fit_transform(X)
    selected_genes = X.columns[var_selector.get_support()]
    X_high_var = pd.DataFrame(X_high_var, columns=selected_genes, index=X.index)
    
    print(f"After variance thresholding: {X_high_var.shape[1]} features")
    
    # If still too many features, use SelectKBest with f_classif
    if X_high_var.shape[1] > n_features:
        selector = SelectKBest(score_func=f_classif, k=min(n_features * 2, X_high_var.shape[1]))
        X_selected = selector.fit_transform(X_high_var, y)
        selected_genes = X_high_var.columns[selector.get_support()]
        
        # Get the top n features based on scores
        scores = selector.scores_[selector.get_support()]
        top_indices = np.argsort(scores)[-n_features:]
        selected_genes = selected_genes[top_indices]
        X_selected = X_high_var[selected_genes]
        
        print(f"Selected {X_selected.shape[1]} most informative features")
        return X_selected, selected_genes
    
    return X_high_var, selected_genes

def train_random_forest(X_train, X_test, y_train, y_test):
    """Train and evaluate a Random Forest classifier with hyperparameter tuning."""
    print("\nTraining Random Forest with hyperparameter tuning...")
    
    # Define the parameter grid
    param_grid = {
        'n_estimators': [200, 500],
        'max_depth': [10, 20, None],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'class_weight': ['balanced', 'balanced_subsample'],
        'max_features': ['sqrt', 'log2']
    }
    
    # Create base model
    rf = RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1, verbose=1)
    
    # Create pipeline with SMOTE and model
    pipeline = ImbPipeline([
        ('smote', SMOTE(random_state=RANDOM_STATE)),
        ('classifier', rf)
    ])
    
    # Grid search with cross-validation
    print("Performing grid search for best parameters...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid={'classifier__' + k: v for k, v in param_grid.items()},
        cv=cv,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )
     
    # Fit the model
    grid_search.fit(X_train, y_train)
    
    # Get the best model
    rf = grid_search.best_estimator_
    
    # Make predictions
    y_pred = rf.predict(X_test)
    y_pred_proba = rf.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print("\nRandom Forest Results:")
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return rf, accuracy, roc_auc

def train_xgboost(X_train, X_test, y_train, y_test):
    """Train and evaluate an XGBoost classifier with hyperparameter tuning."""
    print("\nTraining XGBoost with hyperparameter tuning...")
    
    # Define the parameter grid
    param_grid = {
        'n_estimators': [200, 400],
        'max_depth': [3, 5, 7],
        'learning_rate': [0.01, 0.05, 0.1],
        'subsample': [0.7, 0.8, 0.9],
        'colsample_bytree': [0.7, 0.8, 0.9],
        'gamma': [0, 0.1, 0.2],
        'scale_pos_weight': [y_train.value_counts()[0]/y_train.value_counts()[1]]
    }
    
    # Create base model
    xgb = XGBClassifier(
        eval_metric="logloss",
        use_label_encoder=False,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )
    
    # Create pipeline with SMOTE and model
    pipeline = ImbPipeline([
        ('smote', SMOTE(random_state=RANDOM_STATE)),
        ('classifier', xgb)
    ])
    
    # Grid search with cross-validation
    print("Performing grid search for best parameters...")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    grid_search = GridSearchCV(
        estimator=pipeline,
        param_grid={'classifier__' + k: v for k, v in param_grid.items()},
        cv=cv,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )
    
    # Fit the model
    grid_search.fit(X_train, y_train)
    
    # Get the best model
    xgb = grid_search.best_estimator_
    
    # Make predictions
    y_pred = xgb.predict(X_test)
    y_pred_proba = xgb.predict_proba(X_test)[:, 1]
    
    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_pred_proba)
    
    print("\nXGBoost Results:")
    print(f"Best parameters: {grid_search.best_params_}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return xgb, accuracy, roc_auc

def plot_confusion_matrix(y_true, y_pred, model_name, output_dir="figures"):
    """Plot and save confusion matrix."""
    cm = confusion_matrix(y_true, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=['Sensitive', 'Resistant'],
                yticklabels=['Sensitive', 'Resistant'])
    plt.title(f'Confusion Matrix - {model_name}')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    
    # Create directory if it doesn't exist
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    
    # Save the figure
    plt.tight_layout()
    plt.savefig(f"{output_dir}/confusion_matrix_{model_name.lower().replace(' ', '_')}.png")
    plt.close()

def plot_roc_curve(y_true, y_pred_proba, model_name, output_dir="figures"):
    """Plot and save ROC curve."""
    fpr, tpr, _ = roc_curve(y_true, y_pred_proba)
    roc_auc = auc(fpr, tpr)
    
    plt.figure(figsize=(8, 6))
    plt.plot(fpr, tpr, color='darkorange', lw=2, 
             label=f'ROC curve (area = {roc_auc:.2f})')
    plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'ROC Curve - {model_name}')
    plt.legend(loc="lower right")
    
    # Save the figure
    plt.tight_layout()
    plt.savefig(f"{output_dir}/roc_curve_{model_name.lower().replace(' ', '_')}.png")
    plt.close()

def plot_feature_importance(model, feature_names, model_name, output_dir="figures", top_n=20):
    """Plot and save feature importance."""
    # Get feature importances
    if hasattr(model.named_steps['classifier'], 'feature_importances_'):
        importances = model.named_steps['classifier'].feature_importances_
    else:
        print(f"No feature importances available for {model_name}")
        return
    
    # Create a DataFrame for visualization
    feature_importance = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False).head(top_n)
    
    # Plot
    plt.figure(figsize=(10, 8))
    sns.barplot(x='importance', y='feature', data=feature_importance)
    plt.title(f'Top {top_n} Important Features - {model_name}')
    plt.tight_layout()
    
    # Save the figure
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    plt.savefig(f"{output_dir}/feature_importance_{model_name.lower().replace(' ', '_')}.png")
    plt.close()

# ===============================
# MAIN EXECUTION
# ===============================
if __name__ == "__main__":
    # Create necessary directories
    for directory in ["models", "results", "figures"]:
        Path(directory).mkdir(exist_ok=True)
    
    # ===============================
    # 1. LOAD AND PREPARE DATA
    # ===============================
    data_file = "data/ERplus_Indian_1100_SAMPLES_SYNTHETIC.csv"
    X, y = load_data(data_file)
    
    # ===============================
    # 2. FEATURE ENGINEERING AND SELECTION
    # ===============================
    print("\nPreprocessing features...")
    
    # First handle missing values
    X = X.fillna(0)  # Fill remaining NaNs with 0
    
    # Scale the data first
    print("Scaling features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled = pd.DataFrame(X_scaled, columns=X.columns, index=X.index)
    
    # Then perform initial feature selection to reduce dimensionality
    print("Performing initial feature selection...")
    X_reduced, selected_genes = select_features(X_scaled, y, n_features=1000)
    
    # Create polynomial features on the reduced set
    print("Creating polynomial features...")
    poly = PolynomialFeatures(degree=2, interaction_only=True, include_bias=False)
    X_poly = poly.fit_transform(X_reduced)
    X_poly = pd.DataFrame(X_poly, columns=poly.get_feature_names_out(X_reduced.columns))
    
    # Final feature selection on polynomial features
    print("Performing final feature selection...")
    X_reduced, _ = select_features(X_poly, y, n_features=500)
    
    # ===============================
    # 3. SPLIT DATA
    # ===============================
    print("\nSplitting data into train and test sets...")
    X_train, X_test, y_train, y_test = train_test_split(
        X_reduced, y, 
        test_size=0.2, 
        stratify=y,
        random_state=RANDOM_STATE
    )
    
    print(f"Training set: {X_train.shape[0]} samples")
    print(f"Test set: {X_test.shape[0]} samples")
    
    # ===============================
    # 4. TRAIN MODELS
    # ===============================
    # Train Random Forest
    rf_model, rf_accuracy, rf_auc = train_random_forest(X_train, X_test, y_train, y_test)
    
    # Train XGBoost
    xgb_model, xgb_accuracy, xgb_auc = train_xgboost(X_train, X_test, y_train, y_test)
    
    # ===============================
    # 5. VISUALIZE RESULTS
    # ===============================
    print("\nGenerating visualizations...")
    
    # Confusion Matrices
    plot_confusion_matrix(y_test, rf_model.predict(X_test), "Random Forest")
    plot_confusion_matrix(y_test, xgb_model.predict(X_test), "XGBoost")
    
    # ROC Curves
    plot_roc_curve(y_test, rf_model.predict_proba(X_test)[:, 1], "Random Forest")
    plot_roc_curve(y_test, xgb_model.predict_proba(X_test)[:, 1], "XGBoost")
    
    # Feature Importance
    plot_feature_importance(rf_model, X_reduced.columns, "Random Forest")
    plot_feature_importance(xgb_model, X_reduced.columns, "XGBoost")
    
    # ===============================
    # 6. SAVE FINAL OUTPUTS
    # ===============================
    # Save the best model's parameters and performance
    best_model = rf_model if rf_accuracy > xgb_accuracy else xgb_model
    best_model_name = "Random Forest" if rf_accuracy > xgb_accuracy else "XGBoost"
    
    with open("results/best_model_summary.txt", "w") as f:
        f.write(f"Best Model: {best_model_name}\n")
        f.write(f"Best Accuracy: {max(rf_accuracy, xgb_accuracy):.4f}\n\n")
        f.write("Random Forest Results:\n")
        f.write(f"- Accuracy: {rf_accuracy:.4f}\n")
        f.write(f"- ROC-AUC: {rf_auc:.4f}\n\n")
        f.write("XGBoost Results:\n")
        f.write(f"- Accuracy: {xgb_accuracy:.4f}\n")
        f.write(f"- ROC-AUC: {xgb_auc:.4f}\n")
    
    # Save the reduced dataset and selected features
    X_reduced.to_csv("results/final_expression_500_genes.csv", index=False)
    pd.DataFrame({"gene": selected_genes}).to_csv(
        "results/selected_genes_with_importance.csv", index=False
    )
    
    # Save feature importance for the best model
    if hasattr(best_model.named_steps['classifier'], 'feature_importances_'):
        importances = best_model.named_steps['classifier'].feature_importances_
        feature_importance = pd.DataFrame({
            'feature': X_reduced.columns,
            'importance': importances
        }).sort_values('importance', ascending=False)
        feature_importance.to_csv("results/feature_importance.csv", index=False)
    
    # Save the best model
    joblib.dump(best_model, f"models/best_{best_model_name.lower().replace(' ', '_')}_model.pkl")
    
    print("\n" + "="*50)
    print(f"MODEL TRAINING COMPLETE. Best model: {best_model_name}")
    print(f"Best model accuracy: {max(rf_accuracy, xgb_accuracy):.2%}")
    print("="*50)
    print("\nOutput files saved to:")
    print("- models/: Trained model files")
    print("- results/: Performance metrics and selected features")
    print("- figures/: Visualizations (confusion matrices, ROC curves, feature importance)")
    print("\nDone!")

# ===============================
# END OF SCRIPT
# ===============================

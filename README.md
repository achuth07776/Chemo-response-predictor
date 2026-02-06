# Breast Cancer Chemotherapy Response Prediction

A machine learning project that predicts chemotherapy response in ER+ (Estrogen Receptor Positive) breast cancer patients using gene expression data.

## Overview

This project uses advanced machine learning techniques to predict whether breast cancer patients will be sensitive or resistant to chemotherapy treatment based on their gene expression profiles. The model achieves **92.73% accuracy** using a Random Forest classifier with optimized hyperparameters.

## Features

- **Advanced Feature Engineering**: Polynomial feature generation and intelligent feature selection
- **Multiple ML Models**: Random Forest and XGBoost with hyperparameter tuning
- **Class Imbalance Handling**: SMOTE (Synthetic Minority Over-sampling Technique)
- **Comprehensive Evaluation**: ROC curves, confusion matrices, and feature importance analysis
- **Easy Prediction Interface**: Simple scripts for making predictions on new patient data

## Project Structure

```
.
├── chemotherapy_response_prediction.py  # Main training script
├── predict_chemo_response.py           # Prediction script for new patients
├── create_new_patient.py               # Helper to create patient data templates
├── run_sample_prediction.py            # Quick test script
├── requirements.txt                    # Python dependencies
├── data/
│   └── ERplus_Indian_1100_SAMPLES_SYNTHETIC.csv  # Training dataset
├── models/
│   └── best_random_forest_model.pkl    # Trained model
├── results/
│   ├── best_model_summary.txt          # Model performance summary
│   ├── feature_importance.csv          # Feature importance rankings
│   ├── final_expression_500_genes.csv  # Selected features
│   └── selected_genes_with_importance.csv
└── figures/
    ├── confusion_matrix_*.png          # Confusion matrices
    ├── roc_curve_*.png                 # ROC curves
    └── feature_importance_*.png        # Feature importance plots
```

## Installation

1. Clone this repository:
```bash
git clone <repository-url>
cd <repository-name>
```

2. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Requirements

- Python 3.7+
- numpy >= 1.21.0
- pandas >= 1.3.0
- scikit-learn >= 1.0.0
- xgboost >= 1.5.0
- matplotlib >= 3.4.0
- seaborn >= 0.11.0
- joblib >= 1.1.0
- scipy >= 1.7.0
- imbalanced-learn (for SMOTE)

## Usage

### Training the Model

To train the model from scratch:

```bash
python chemotherapy_response_prediction.py
```

This will:
- Load and preprocess the gene expression data
- Perform feature selection and engineering
- Train Random Forest and XGBoost models with hyperparameter tuning
- Generate evaluation metrics and visualizations
- Save the best model to `models/`

### Making Predictions

To predict chemotherapy response for new patients:

```bash
python predict_chemo_response.py --input <input_file.csv> --output <output_file.csv>
```

Example:
```bash
python predict_chemo_response.py --input sample_patients.csv --output predictions.csv
```

### Quick Test

Run a quick prediction test:

```bash
python run_sample_prediction.py
```

## Model Performance

### Best Model: Random Forest

- **Accuracy**: 92.73%
- **ROC-AUC**: 98.27%

### XGBoost Performance

- **Accuracy**: 85.91%
- **ROC-AUC**: 92.99%

## Methodology

1. **Data Preprocessing**
   - Numeric conversion and missing value imputation
   - Standard scaling of features

2. **Feature Engineering**
   - Variance thresholding to remove low-variance features
   - SelectKBest with f_classif for initial feature selection
   - Polynomial feature generation (degree 2, interaction only)
   - Final selection of top 500 features

3. **Model Training**
   - SMOTE for handling class imbalance
   - 5-fold stratified cross-validation
   - Grid search for hyperparameter optimization
   - Ensemble methods (Random Forest and XGBoost)

4. **Evaluation**
   - Confusion matrices
   - ROC curves and AUC scores
   - Feature importance analysis
   - Classification reports

## Input Data Format

Input CSV files should contain gene expression values with one row per patient. The training data includes a `chemo_response` column where:
- `0` = Sensitive to chemotherapy
- `1` = Resistant to chemotherapy

For prediction, the `chemo_response` column is not required.

## Output Format

Predictions are saved as CSV files with the following columns:
- Original patient data columns
- `predicted_class`: 0 (Sensitive) or 1 (Resistant)
- `probability_sensitive`: Probability of being sensitive
- `probability_resistant`: Probability of being resistant
- `prediction`: Human-readable prediction (Sensitive/Resistant)

## Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

## License

[Add your license here]

## Citation

If you use this code in your research, please cite:

```
[Add citation information here]
```

## Contact

[Add contact information here]

## Acknowledgments

- Dataset: ER+ Indian breast cancer patient synthetic data (1100 samples)
- Built with scikit-learn, XGBoost, and other open-source libraries

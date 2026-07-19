"""
Fintech Fraud & Risk Analytics - Machine Learning Training Module
Combines XGBoost (supervised) and Isolation Forest (unsupervised) for fraud detection.
Target Detection Rate: 94%
"""

import pandas as pd
import numpy as np
from datetime import datetime
import logging
import pickle
import os
from pathlib import Path
from typing import Dict, Tuple, List, Optional

from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import RobustScaler
from sklearn.ensemble import IsolationForest
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, roc_curve,
    auc, precision_recall_curve, f1_score, precision_score, recall_score,
    accuracy_score, matthews_corrcoef
)
import xgboost as xgb
import matplotlib.pyplot as plt
import seaborn as sns

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('logs/ml_training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class MLFraudDetector:
    """
    Dual-model fraud detection system combining XGBoost and Isolation Forest.
    
    Architecture:
    - XGBoost: Supervised learning on labeled patterns
    - Isolation Forest: Unsupervised anomaly detection
    - Combined Score: Weighted ensemble of both models
    """
    
    def __init__(self):
        """Initialize ML fraud detector."""
        self.xgb_model = None
        self.iso_forest_model = None
        self.scaler = RobustScaler()
        self.feature_columns = []
        self.models = {}
        logger.info("Initialized MLFraudDetector")
    
    # ========================================================================
    # DATA LOADING AND PREPARATION
    # ========================================================================
    
    def load_engineered_features(self, filepath: str = '../data/engineered_features.csv') -> pd.DataFrame:
        """
        Load engineered features from CSV.
        
        Args:
            filepath: Path to engineered features CSV
            
        Returns:
            DataFrame with engineered features
        """
        logger.info(f"Loading engineered features from {filepath}...")
        
        df = pd.read_csv(filepath)
        logger.info(f"Loaded {len(df)} records with {len(df.columns)} features")
        
        return df
    
    def prepare_training_data(self, df: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Prepare training and testing data.
        
        Args:
            df: DataFrame with engineered features
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        logger.info("Preparing training data...")
        
        # Define columns to exclude
        exclude_cols = [
            'transaction_id', 'user_id', 'timestamp', 'device_id', 'ip_address',
            'merchant_category', 'hour', 'id', 'is_fraud'
        ]
        
        # Feature and target columns
        feature_cols = [col for col in df.columns if col not in exclude_cols]
        self.feature_columns = feature_cols
        
        X = df[feature_cols].copy()
        y = df['is_fraud'].copy()
        
        logger.info(f"Feature columns ({len(feature_cols)}): {feature_cols[:5]}...")
        logger.info(f"Target distribution: {y.value_counts().to_dict()}")
        logger.info(f"Fraud rate: {y.mean():.2%}")
        
        # Split data: 70% train, 30% test (stratified)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.3,
            random_state=42,
            stratify=y
        )
        
        logger.info(f"Train set: {X_train.shape}, Fraud: {y_train.mean():.2%}")
        logger.info(f"Test set: {X_test.shape}, Fraud: {y_test.mean():.2%}")
        
        return X_train, X_test, y_train, y_test
    
    def handle_class_imbalance(self, X_train: pd.DataFrame, y_train: pd.Series) -> Tuple[pd.DataFrame, pd.Series]:
        """
        Handle class imbalance using SMOTE (Synthetic Minority Oversampling).
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Balanced training data
        """
        logger.info("Handling class imbalance with SMOTE...")
        
        try:
            from imblearn.over_sampling import SMOTE
            
            smote = SMOTE(random_state=42, k_neighbors=5)
            X_train_balanced, y_train_balanced = smote.fit_resample(X_train, y_train)
            
            logger.info(f"After SMOTE: {X_train_balanced.shape}")
            logger.info(f"New fraud rate: {y_train_balanced.mean():.2%}")
            
            return X_train_balanced, y_train_balanced
        
        except ImportError:
            logger.warning("imbalanced-learn not installed. Using class weights instead.")
            return X_train, y_train
    
    # ========================================================================
    # MODEL 1: XGBOOST (SUPERVISED LEARNING)
    # ========================================================================
    
    def train_xgboost(self, X_train: pd.DataFrame, y_train: pd.Series) -> xgb.XGBClassifier:
        """
        Train XGBoost model for supervised fraud detection.
        
        Args:
            X_train: Training features
            y_train: Training labels
            
        Returns:
            Trained XGBoost model
        """
        logger.info("="*80)
        logger.info("TRAINING XGBOOST MODEL")
        logger.info("="*80)
        
        # Calculate scale_pos_weight for imbalanced data
        fraud_count = (y_train == 1).sum()
        legit_count = (y_train == 0).sum()
        scale_pos_weight = legit_count / fraud_count
        
        logger.info(f"Scale POS Weight: {scale_pos_weight:.2f} (legit/fraud ratio)")
        
        # Initialize XGBoost
        xgb_model = xgb.XGBClassifier(
            n_estimators=200,
            max_depth=7,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            random_state=42,
            tree_method='hist',
            objective='binary:logistic',
            eval_metric='logloss',
            n_jobs=-1,
            verbosity=0
        )
        
        # Train with early stopping
        logger.info("Training XGBoost with early stopping...")
        start_time = datetime.utcnow()
        
        xgb_model.fit(
            X_train, y_train,
            eval_set=[(X_train, y_train)],
            early_stopping_rounds=20,
            verbose=False
        )
        
        duration = (datetime.utcnow() - start_time).total_seconds()
        logger.info(f"XGBoost training complete in {duration:.2f} seconds")
        
        self.xgb_model = xgb_model
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': xgb_model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        logger.info("\nTop 10 Important Features (XGBoost):")
        for idx, row in feature_importance.head(10).iterrows():
            logger.info(f"  {row['feature']:30s}: {row['importance']:.4f}")
        
        return xgb_model
    
    # ========================================================================
    # MODEL 2: ISOLATION FOREST (UNSUPERVISED ANOMALY DETECTION)
    # ========================================================================
    
    def train_isolation_forest(self, X_train: pd.DataFrame) -> IsolationForest:
        """
        Train Isolation Forest for unsupervised anomaly detection.
        Detects 'novel' fraud patterns not seen in training data.
        
        Args:
            X_train: Training features (unsupervised, doesn't use labels)
            
        Returns:
            Trained Isolation Forest model
        """
        logger.info("="*80)
        logger.info("TRAINING ISOLATION FOREST MODEL")
        logger.info("="*80)
        
        # Initialize Isolation Forest
        # contamination = expected proportion of outliers
        iso_forest = IsolationForest(
            n_estimators=200,
            contamination=0.02,  # 2% expected anomalies
            random_state=42,
            n_jobs=-1,
            verbose=0
        )
        
        logger.info("Training Isolation Forest for anomaly detection...")
        start_time = datetime.utcnow()
        
        iso_forest.fit(X_train)
        
        duration = (datetime.utcnow() - start_time).total_seconds()
        logger.info(f"Isolation Forest training complete in {duration:.2f} seconds")
        
        self.iso_forest_model = iso_forest
        
        # Get anomaly scores
        scores = iso_forest.score_samples(X_train)
        logger.info(f"Anomaly scores - Min: {scores.min():.4f}, Max: {scores.max():.4f}")
        logger.info(f"Anomaly scores - Mean: {scores.mean():.4f}, Std: {scores.std():.4f}")
        
        return iso_forest
    
    # ========================================================================
    # COMBINED RISK SCORING
    # ========================================================================
    
    def calculate_combined_risk_score(
        self, 
        X: pd.DataFrame,
        xgb_weight: float = 0.7,
        iso_weight: float = 0.3
    ) -> np.ndarray:
        """
        Calculate combined risk score from both models.
        
        Risk Score = (XGBoost_prob * xgb_weight) + (ISO_anomaly_score * iso_weight)
        
        Args:
            X: Features for scoring
            xgb_weight: Weight for XGBoost probability (default 0.7 = 70%)
            iso_weight: Weight for Isolation Forest anomaly score (default 0.3 = 30%)
            
        Returns:
            Combined risk scores (0-1 scale)
        """
        logger.info(f"Calculating combined risk scores (XGB: {xgb_weight*100:.0f}%, ISO: {iso_weight*100:.0f}%)")
        
        # Get XGBoost probability predictions
        xgb_proba = self.xgb_model.predict_proba(X)[:, 1]
        
        # Get Isolation Forest anomaly scores (convert from -1 to 1 scale)
        iso_scores = self.iso_forest_model.score_samples(X)
        # Normalize to 0-1 scale
        iso_scores_normalized = (iso_scores - iso_scores.min()) / (iso_scores.max() - iso_scores.min())
        # Invert so higher = more anomalous
        iso_scores_normalized = 1 - iso_scores_normalized
        
        # Combine scores
        combined_scores = (xgb_proba * xgb_weight) + (iso_scores_normalized * iso_weight)
        
        logger.info(f"Combined scores - Min: {combined_scores.min():.4f}, Max: {combined_scores.max():.4f}")
        logger.info(f"Combined scores - Mean: {combined_scores.mean():.4f}, Std: {combined_scores.std():.4f}")
        
        return combined_scores
    
    # ========================================================================
    # MODEL EVALUATION
    # ========================================================================
    
    def evaluate_models(
        self, 
        X_test: pd.DataFrame, 
        y_test: pd.Series,
        threshold: float = 0.5
    ) -> Dict:
        """
        Comprehensive model evaluation with multiple metrics.
        
        Args:
            X_test: Test features
            y_test: Test labels
            threshold: Decision threshold for classification
            
        Returns:
            Dictionary with evaluation metrics
        """
        logger.info("="*80)
        logger.info("MODEL EVALUATION")
        logger.info("="*80)
        
        # Get predictions from all models
        xgb_proba = self.xgb_model.predict_proba(X_test)[:, 1]
        xgb_pred = (xgb_proba >= threshold).astype(int)
        
        iso_scores = self.iso_forest_model.score_samples(X_test)
        iso_scores_normalized = (iso_scores - iso_scores.min()) / (iso_scores.max() - iso_scores.min())
        iso_scores_normalized = 1 - iso_scores_normalized
        iso_pred = (iso_scores_normalized >= threshold).astype(int)
        
        # Combined predictions
        combined_scores = self.calculate_combined_risk_score(X_test)
        combined_pred = (combined_scores >= threshold).astype(int)
        
        # Store predictions for later use
        self.models['xgb_proba'] = xgb_proba
        self.models['iso_scores'] = iso_scores_normalized
        self.models['combined_scores'] = combined_scores
        
        # ====== XGBoost Evaluation ======
        logger.info("\n" + "-"*80)
        logger.info("XGBOOST MODEL PERFORMANCE")
        logger.info("-"*80)
        
        xgb_auc = roc_auc_score(y_test, xgb_proba)
        xgb_f1 = f1_score(y_test, xgb_pred)
        xgb_precision = precision_score(y_test, xgb_pred)
        xgb_recall = recall_score(y_test, xgb_pred)
        xgb_accuracy = accuracy_score(y_test, xgb_pred)
        xgb_mcc = matthews_corrcoef(y_test, xgb_pred)
        
        logger.info(f"AUC-ROC:    {xgb_auc:.4f}")
        logger.info(f"Accuracy:   {xgb_accuracy:.4f}")
        logger.info(f"Precision:  {xgb_precision:.4f}")
        logger.info(f"Recall:     {xgb_recall:.4f} ← Detection Rate")
        logger.info(f"F1 Score:   {xgb_f1:.4f}")
        logger.info(f"MCC:        {xgb_mcc:.4f}")
        
        # ====== Isolation Forest Evaluation ======
        logger.info("\n" + "-"*80)
        logger.info("ISOLATION FOREST MODEL PERFORMANCE")
        logger.info("-"*80)
        
        iso_auc = roc_auc_score(y_test, iso_scores_normalized)
        iso_f1 = f1_score(y_test, iso_pred)
        iso_precision = precision_score(y_test, iso_pred)
        iso_recall = recall_score(y_test, iso_pred)
        iso_accuracy = accuracy_score(y_test, iso_pred)
        iso_mcc = matthews_corrcoef(y_test, iso_pred)
        
        logger.info(f"AUC-ROC:    {iso_auc:.4f}")
        logger.info(f"Accuracy:   {iso_accuracy:.4f}")
        logger.info(f"Precision:  {iso_precision:.4f}")
        logger.info(f"Recall:     {iso_recall:.4f} ← Detection Rate")
        logger.info(f"F1 Score:   {iso_f1:.4f}")
        logger.info(f"MCC:        {iso_mcc:.4f}")
        
        # ====== Combined Model Evaluation ======
        logger.info("\n" + "-"*80)
        logger.info("COMBINED ENSEMBLE MODEL PERFORMANCE")
        logger.info("-"*80)
        
        combined_auc = roc_auc_score(y_test, combined_scores)
        combined_f1 = f1_score(y_test, combined_pred)
        combined_precision = precision_score(y_test, combined_pred)
        combined_recall = recall_score(y_test, combined_pred)
        combined_accuracy = accuracy_score(y_test, combined_pred)
        combined_mcc = matthews_corrcoef(y_test, combined_pred)
        
        logger.info(f"AUC-ROC:    {combined_auc:.4f}")
        logger.info(f"Accuracy:   {combined_accuracy:.4f}")
        logger.info(f"Precision:  {combined_precision:.4f}")
        logger.info(f"Recall:     {combined_recall:.4f} ← Detection Rate ⭐")
        logger.info(f"F1 Score:   {combined_f1:.4f}")
        logger.info(f"MCC:        {combined_mcc:.4f}")
        
        # Check if target detection rate (94%) met
        target_recall = 0.94
        if combined_recall >= target_recall:
            logger.info(f"\n✅ TARGET DETECTION RATE MET: {combined_recall:.2%} >= {target_recall:.2%}")
        else:
            logger.warning(f"\n⚠️  TARGET DETECTION RATE NOT MET: {combined_recall:.2%} < {target_recall:.2%}")
        
        return {
            'xgb': {
                'auc': xgb_auc,
                'accuracy': xgb_accuracy,
                'precision': xgb_precision,
                'recall': xgb_recall,
                'f1': xgb_f1,
                'mcc': xgb_mcc
            },
            'iso_forest': {
                'auc': iso_auc,
                'accuracy': iso_accuracy,
                'precision': iso_precision,
                'recall': iso_recall,
                'f1': iso_f1,
                'mcc': iso_mcc
            },
            'combined': {
                'auc': combined_auc,
                'accuracy': combined_accuracy,
                'precision': combined_precision,
                'recall': combined_recall,
                'f1': combined_f1,
                'mcc': combined_mcc,
                'target_met': combined_recall >= target_recall
            }
        }
    
    # ========================================================================
    # CLASSIFICATION REPORTS AND CONFUSION MATRICES
    # ========================================================================
    
    def generate_classification_reports(self, X_test: pd.DataFrame, y_test: pd.Series, threshold: float = 0.5) -> Dict:
        """
        Generate detailed classification reports for all models.
        
        Args:
            X_test: Test features
            y_test: Test labels
            threshold: Decision threshold
            
        Returns:
            Dictionary with classification reports
        """
        logger.info("="*80)
        logger.info("CLASSIFICATION REPORTS")
        logger.info("="*80)
        
        # XGBoost
        xgb_proba = self.xgb_model.predict_proba(X_test)[:, 1]
        xgb_pred = (xgb_proba >= threshold).astype(int)
        
        # Isolation Forest
        iso_scores = self.iso_forest_model.score_samples(X_test)
        iso_scores_normalized = (iso_scores - iso_scores.min()) / (iso_scores.max() - iso_scores.min())
        iso_scores_normalized = 1 - iso_scores_normalized
        iso_pred = (iso_scores_normalized >= threshold).astype(int)
        
        # Combined
        combined_scores = self.calculate_combined_risk_score(X_test)
        combined_pred = (combined_scores >= threshold).astype(int)
        
        # Generate reports
        logger.info("\n" + "-"*80)
        logger.info("XGBOOST CLASSIFICATION REPORT")
        logger.info("-"*80)
        xgb_report = classification_report(y_test, xgb_pred, target_names=['Legitimate', 'Fraud'])
        logger.info("\n" + xgb_report)
        
        logger.info("\n" + "-"*80)
        logger.info("ISOLATION FOREST CLASSIFICATION REPORT")
        logger.info("-"*80)
        iso_report = classification_report(y_test, iso_pred, target_names=['Legitimate', 'Fraud'])
        logger.info("\n" + iso_report)
        
        logger.info("\n" + "-"*80)
        logger.info("COMBINED ENSEMBLE CLASSIFICATION REPORT")
        logger.info("-"*80)
        combined_report = classification_report(y_test, combined_pred, target_names=['Legitimate', 'Fraud'])
        logger.info("\n" + combined_report)
        
        return {
            'xgb': xgb_report,
            'iso_forest': iso_report,
            'combined': combined_report,
            'xgb_pred': xgb_pred,
            'iso_pred': iso_pred,
            'combined_pred': combined_pred
        }
    
    def generate_confusion_matrices(self, reports_dict: Dict, y_test: pd.Series) -> Dict:
        """
        Generate and log confusion matrices for all models.
        
        Args:
            reports_dict: Dictionary containing predictions
            y_test: Test labels
            
        Returns:
            Dictionary with confusion matrices
        """
        logger.info("="*80)
        logger.info("CONFUSION MATRICES")
        logger.info("="*80)
        
        # XGBoost Confusion Matrix
        xgb_cm = confusion_matrix(y_test, reports_dict['xgb_pred'])
        logger.info("\nXGBOOST CONFUSION MATRIX:")
        logger.info(f"                Predicted")
        logger.info(f"                Legit  Fraud")
        logger.info(f"Actual Legit   [{xgb_cm[0,0]:5d} {xgb_cm[0,1]:5d}]")
        logger.info(f"       Fraud   [{xgb_cm[1,0]:5d} {xgb_cm[1,1]:5d}]")
        
        tn, fp, fn, tp = xgb_cm.ravel()
        logger.info(f"Sensitivity (Recall): {tp/(tp+fn):.4f}")
        logger.info(f"Specificity: {tn/(tn+fp):.4f}")
        logger.info(f"False Positive Rate: {fp/(fp+tn):.4f}")
        
        # Isolation Forest Confusion Matrix
        iso_cm = confusion_matrix(y_test, reports_dict['iso_pred'])
        logger.info("\nISOLATION FOREST CONFUSION MATRIX:")
        logger.info(f"                Predicted")
        logger.info(f"                Legit  Fraud")
        logger.info(f"Actual Legit   [{iso_cm[0,0]:5d} {iso_cm[0,1]:5d}]")
        logger.info(f"       Fraud   [{iso_cm[1,0]:5d} {iso_cm[1,1]:5d}]")
        
        tn, fp, fn, tp = iso_cm.ravel()
        logger.info(f"Sensitivity (Recall): {tp/(tp+fn):.4f}")
        logger.info(f"Specificity: {tn/(tn+fp):.4f}")
        logger.info(f"False Positive Rate: {fp/(fp+tn):.4f}")
        
        # Combined Confusion Matrix
        combined_cm = confusion_matrix(y_test, reports_dict['combined_pred'])
        logger.info("\nCOMBINED ENSEMBLE CONFUSION MATRIX:")
        logger.info(f"                Predicted")
        logger.info(f"                Legit  Fraud")
        logger.info(f"Actual Legit   [{combined_cm[0,0]:5d} {combined_cm[0,1]:5d}]")
        logger.info(f"       Fraud   [{combined_cm[1,0]:5d} {combined_cm[1,1]:5d}]")
        
        tn, fp, fn, tp = combined_cm.ravel()
        logger.info(f"Sensitivity (Recall): {tp/(tp+fn):.4f}")
        logger.info(f"Specificity: {tn/(tn+fp):.4f}")
        logger.info(f"False Positive Rate: {fp/(fp+tn):.4f}")
        
        return {
            'xgb': xgb_cm,
            'iso_forest': iso_cm,
            'combined': combined_cm
        }
    
    # ========================================================================
    # THRESHOLD OPTIMIZATION
    # ========================================================================
    
    def optimize_threshold(self, X_test: pd.DataFrame, y_test: pd.Series) -> float:
        """
        Find optimal classification threshold to maximize F1 score.
        
        Args:
            X_test: Test features
            y_test: Test labels
            
        Returns:
            Optimal threshold
        """
        logger.info("="*80)
        logger.info("THRESHOLD OPTIMIZATION")
        logger.info("="*80)
        
        # Get combined scores
        combined_scores = self.calculate_combined_risk_score(X_test)
        
        # Test various thresholds
        thresholds = np.arange(0.3, 0.9, 0.01)
        f1_scores = []
        recalls = []
        precisions = []
        
        for threshold in thresholds:
            pred = (combined_scores >= threshold).astype(int)
            f1 = f1_score(y_test, pred)
            recall = recall_score(y_test, pred)
            precision = precision_score(y_test, pred)
            
            f1_scores.append(f1)
            recalls.append(recall)
            precisions.append(precision)
        
        # Find optimal threshold (max F1)
        optimal_idx = np.argmax(f1_scores)
        optimal_threshold = thresholds[optimal_idx]
        optimal_f1 = f1_scores[optimal_idx]
        optimal_recall = recalls[optimal_idx]
        optimal_precision = precisions[optimal_idx]
        
        logger.info(f"Optimal Threshold: {optimal_threshold:.2f}")
        logger.info(f"  F1 Score:  {optimal_f1:.4f}")
        logger.info(f"  Precision: {optimal_precision:.4f}")
        logger.info(f"  Recall:    {optimal_recall:.4f}")
        
        # Find threshold for 94% detection rate
        target_recall = 0.94
        closest_idx = np.argmin(np.abs(np.array(recalls) - target_recall))
        threshold_94 = thresholds[closest_idx]
        
        logger.info(f"\nThreshold for {target_recall:.0%} Detection Rate: {threshold_94:.2f}")
        logger.info(f"  Achieved Recall: {recalls[closest_idx]:.4f}")
        logger.info(f"  Precision: {precisions[closest_idx]:.4f}")
        logger.info(f"  F1 Score: {f1_scores[closest_idx]:.4f}")
        
        return optimal_threshold
    
    # ========================================================================
    # MODEL PERSISTENCE
    # ========================================================================
    
    def save_models(self, model_dir: str = '../models') -> None:
        """
        Save trained models to disk.
        
        Args:
            model_dir: Directory to save models
        """
        logger.info("="*80)
        logger.info("SAVING TRAINED MODELS")
        logger.info("="*80)
        
        os.makedirs(model_dir, exist_ok=True)
        
        # Save XGBoost
        xgb_path = os.path.join(model_dir, 'xgboost_fraud_detector.pkl')
        with open(xgb_path, 'wb') as f:
            pickle.dump(self.xgb_model, f)
        logger.info(f"✓ XGBoost saved to {xgb_path}")
        
        # Save Isolation Forest
        iso_path = os.path.join(model_dir, 'isolation_forest_detector.pkl')
        with open(iso_path, 'wb') as f:
            pickle.dump(self.iso_forest_model, f)
        logger.info(f"✓ Isolation Forest saved to {iso_path}")
        
        # Save complete ensemble
        ensemble_path = os.path.join(model_dir, 'fraud_ensemble_model.pkl')
        ensemble_dict = {
            'xgboost': self.xgb_model,
            'isolation_forest': self.iso_forest_model,
            'feature_columns': self.feature_columns,
            'scaler': self.scaler,
            'created_at': datetime.utcnow().isoformat()
        }
        with open(ensemble_path, 'wb') as f:
            pickle.dump(ensemble_dict, f)
        logger.info(f"✓ Ensemble saved to {ensemble_path}")
        
        logger.info("All models saved successfully!")
    
    def load_models(self, model_dir: str = '../models') -> None:
        """
        Load pre-trained models from disk.
        
        Args:
            model_dir: Directory containing saved models
        """
        logger.info("Loading pre-trained models...")
        
        # Load ensemble
        ensemble_path = os.path.join(model_dir, 'fraud_ensemble_model.pkl')
        with open(ensemble_path, 'rb') as f:
            ensemble_dict = pickle.load(f)
        
        self.xgb_model = ensemble_dict['xgboost']
        self.iso_forest_model = ensemble_dict['isolation_forest']
        self.feature_columns = ensemble_dict['feature_columns']
        
        logger.info("Models loaded successfully!")


def main():
    """Main execution function."""
    os.makedirs('../logs', exist_ok=True)
    os.makedirs('../models', exist_ok=True)
    
    try:
        logger.info("\n" + "="*80)
        logger.info("FRAUD DETECTION ML TRAINING PIPELINE")
        logger.info("Combining XGBoost (Supervised) + Isolation Forest (Unsupervised)")
        logger.info("Target Detection Rate: 94%")
        logger.info("="*80)
        
        # Initialize detector
        detector = MLFraudDetector()
        
        # Load engineered features
        df = detector.load_engineered_features()
        
        # Prepare training data
        X_train, X_test, y_train, y_test = detector.prepare_training_data(df)
        
        # Handle class imbalance
        X_train_balanced, y_train_balanced = detector.handle_class_imbalance(X_train, y_train)
        
        # Train XGBoost model
        xgb_model = detector.train_xgboost(X_train_balanced, y_train_balanced)
        
        # Train Isolation Forest model
        iso_forest_model = detector.train_isolation_forest(X_train)
        
        # Evaluate models
        metrics = detector.evaluate_models(X_test, y_test)
        
        # Generate classification reports
        reports = detector.generate_classification_reports(X_test, y_test)
        
        # Generate confusion matrices
        confusion_matrices = detector.generate_confusion_matrices(reports, y_test)
        
        # Optimize threshold
        optimal_threshold = detector.optimize_threshold(X_test, y_test)
        
        # Save models
        detector.save_models()
        
        logger.info("\n" + "="*80)
        logger.info("ML TRAINING PIPELINE COMPLETE")
        logger.info("="*80)
        
    except Exception as e:
        logger.error(f"ML Training failed: {str(e)}", exc_info=True)
        raise


if __name__ == '__main__':
    main()

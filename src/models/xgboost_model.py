"""XGBoost model for healthcare prediction"""
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix


class XGBoostModel:
    """XGBoost classifier with automatic class imbalance handling"""
    
    def __init__(self, n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42):
        try:
            from xgboost import XGBClassifier
        except ImportError:
            raise ImportError("XGBoost not installed. Install with: pip install xgboost")
        
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.learning_rate = learning_rate
        self.random_state = random_state
        
        self.model = XGBClassifier(
            n_estimators=n_estimators,
            max_depth=max_depth,
            learning_rate=learning_rate,
            random_state=random_state,
            scale_pos_weight=1,
            eval_metric='logloss',
            verbosity=0
        )
        
        self.is_trained = False
        self.n_features = None
    
    def fit(self, X_train, y_train, verbose=False):
        if X_train.shape[0] == 0:
            raise ValueError("Training data cannot be empty")
        
        self.n_features = X_train.shape[1]
        
        neg_count = (y_train == 0).sum()
        pos_count = (y_train == 1).sum()
        scale_pos_weight = neg_count / pos_count if pos_count > 0 else 1
        self.model.set_params(scale_pos_weight=scale_pos_weight)
        
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        y_pred = self.model.predict(X_train)
        train_accuracy = accuracy_score(y_train, y_pred)
        
        if verbose:
            print(f"  XGBoost Training:")
            print(f"    - Accuracy: {train_accuracy:.4f}")
            print(f"    - Scale Pos Weight: {scale_pos_weight:.4f}")
        
        return {'accuracy': train_accuracy}
    
    def predict(self, X):
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        return self.model.predict(X)
    
    def predict_proba(self, X):
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        return self.model.predict_proba(X)
    
    def evaluate(self, X_test, y_test, verbose=False):
        if not self.is_trained:
            raise ValueError("Model must be trained first")
        
        y_pred = self.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm,
        }
        
        if verbose:
            print(f"XGBoost Evaluation:")
            print(f"  Accuracy:  {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall:    {recall:.4f}")
            print(f"  F1-Score:  {f1:.4f}")
            print(f"  Confusion Matrix: {cm}")
        
        return metrics

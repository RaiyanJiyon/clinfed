"""Logistic Regression model for federated healthcare ML"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from io import BytesIO

from src.config.config import RANDOM_SEED, MAX_ITER, DECISION_THRESHOLD, LEARNING_RATE, CLASS_WEIGHT


class LogisticRegressionModel:
    """Logistic Regression wrapper for federated learning with healthcare data"""
    
    def __init__(self, learning_rate=None, max_iter=None, random_state=None, class_weight=None):
        self.learning_rate = learning_rate if learning_rate is not None else LEARNING_RATE
        self.max_iter = max_iter if max_iter is not None else MAX_ITER
        self.random_state = random_state if random_state is not None else RANDOM_SEED
        self.class_weight = class_weight if class_weight is not None else CLASS_WEIGHT
        self.decision_threshold = DECISION_THRESHOLD
        
        self.model = LogisticRegression(
            max_iter=self.max_iter,
            random_state=self.random_state,
            solver='lbfgs',
            C=1.0,
            class_weight=self.class_weight,
            verbose=0
        )
        
        self.is_trained = False
        self.n_features = None
    
    def fit(self, X_train, y_train, verbose=False):
        if X_train.shape[0] == 0:
            raise ValueError("Training data cannot be empty")
        
        self.n_features = X_train.shape[1]
        self.model.fit(X_train, y_train)
        self.is_trained = True
        
        y_pred = self.model.predict(X_train)
        train_accuracy = accuracy_score(y_train, y_pred)
        train_loss = self._calculate_loss(X_train, y_train)
        
        if verbose:
            print(f"  Training complete:")
            print(f"    - Accuracy: {train_accuracy:.4f}")
            print(f"    - Loss (neg log-likelihood): {train_loss:.4f}")
        
        return {'accuracy': train_accuracy, 'loss': train_loss}
    
    def predict(self, X, use_custom_threshold=True):
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        if use_custom_threshold and self.decision_threshold != 0.5:
            probas = self.model.predict_proba(X)[:, 1]
            return (probas >= self.decision_threshold).astype(int)
        else:
            return self.model.predict(X)
    
    def set_decision_threshold(self, threshold):
        """Set custom decision threshold for clinical recall/precision tradeoff"""
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Threshold must be between 0.0 and 1.0")
        
        self.decision_threshold = threshold
        print(f"  Decision threshold set to {threshold:.2f}")
        print(f"  Effect: {'Higher recall' if threshold < 0.5 else 'Higher precision' if threshold > 0.5 else 'Balanced'}")
    
    def predict_proba(self, X):
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        return self.model.predict_proba(X)
    
    def evaluate(self, X_test, y_test, verbose=False):
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        y_pred = self.predict(X_test)
        
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        loss = self._calculate_loss(X_test, y_test)
        
        metrics = {
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm,
            'loss': loss
        }
        
        if verbose:
            print(f"Evaluation Metrics:")
            print(f"  Accuracy:  {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall:    {recall:.4f}")
            print(f"  F1-Score:  {f1:.4f}")
            print(f"  Loss:      {loss:.4f}")
            print(f"  Confusion Matrix:")
            print(f"    {cm}")
        
        return metrics
    
    def get_weights(self):
        """Extract model weights for federated averaging"""
        if not self.is_trained:
            raise ValueError("Model must be trained before getting weights")
        
        return {
            'coef': self.model.coef_.flatten().copy(),
            'intercept': self.model.intercept_.copy(),
            'classes': self.model.classes_.copy()
        }
    
    def set_weights(self, weights):
        """Apply aggregated weights from federated learning server"""
        if isinstance(weights, dict):
            coef = weights['coef']
            intercept = weights['intercept']
            classes = weights.get('classes', np.array([0, 1]))
        else:
            raise ValueError("Weights must be a dictionary with 'coef', 'intercept', and 'classes' keys")
        
        self.model.coef_ = coef.reshape(1, -1)
        self.model.intercept_ = np.array(intercept)
        self.model.classes_ = np.array(classes)
        self.is_trained = True
    
    def get_weights_dict(self):
        return self.get_weights()
    
    def set_weights_dict(self, weights_dict):
        self.set_weights(weights_dict)
    
    def serialize_weights(self):
        """Serialize weights for network transmission in federated learning"""
        weights = self.get_weights()
        buffer = BytesIO()
        np.savez(buffer, coef=weights['coef'], intercept=weights['intercept'], classes=weights['classes'])
        buffer.seek(0)
        return buffer.read()
    
    @staticmethod
    def deserialize_weights(weights_bytes):
        buffer = BytesIO(weights_bytes)
        loaded = np.load(buffer)
        return {
            'coef': loaded['coef'],
            'intercept': loaded['intercept'],
            'classes': loaded['classes']
        }
    
    def get_num_parameters(self):
        if not self.is_trained:
            return None
        
        weights = self.get_weights()
        return len(weights['coef']) + len(weights['intercept'])
    
    def _calculate_loss(self, X, y):
        """Binary cross-entropy loss for classification"""
        y_pred_proba = self.predict_proba(X)
        epsilon = 1e-15
        y_pred_proba = np.clip(y_pred_proba, epsilon, 1 - epsilon)
        loss = -np.mean(y * np.log(y_pred_proba[:, 1]) + (1 - y) * np.log(y_pred_proba[:, 0]))
        return loss
    
    def reset(self):
        self.model = LogisticRegression(
            max_iter=self.max_iter,
            random_state=self.random_state,
            solver='lbfgs',
            C=1.0,
            class_weight=self.class_weight
        )
        self.is_trained = False
        self.n_features = None

"""Multi-Layer Perceptron (Neural Network) for federated healthcare ML"""
import numpy as np
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, roc_auc_score
from sklearn.preprocessing import StandardScaler

from src.config.config import RANDOM_SEED, DECISION_THRESHOLD


class MLPModel:
    """PyTorch-based MLP for federated learning. Architecture: 31 → 64 → 32 → 1"""
    
    def __init__(self, input_dim=31, hidden_layers=None, dropout_rate=0.2, 
                 learning_rate=0.001, batch_size=32, epochs=20, random_state=None):
        import torch
        import torch.nn as nn
        
        self.torch = torch
        self.nn = nn
        self.input_dim = input_dim
        self.hidden_layers = hidden_layers if hidden_layers is not None else [64, 32]
        self.dropout_rate = dropout_rate
        self.learning_rate = learning_rate
        self.batch_size = batch_size
        self.epochs = epochs
        self.random_state = random_state if random_state is not None else RANDOM_SEED
        self.decision_threshold = DECISION_THRESHOLD
        
        self.torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        
        self.device = self.torch.device("cuda" if self.torch.cuda.is_available() else "cpu")
        self.model = self._build_network()
        self.model.to(self.device)
        
        self.is_trained = False
        self.n_features = None
        self.scaler = None
        self.optimizer = None
        self.criterion = None
    
    def _build_network(self):
        layers = []
        prev_dim = self.input_dim
        
        for hidden_dim in self.hidden_layers:
            layers.append(self.nn.Linear(prev_dim, hidden_dim))
            layers.append(self.nn.ReLU())
            layers.append(self.nn.Dropout(self.dropout_rate))
            prev_dim = hidden_dim
        
        layers.append(self.nn.Linear(prev_dim, 1))
        layers.append(self.nn.Sigmoid())
        
        return self.nn.Sequential(*layers)
    
    def fit(self, X_train, y_train, X_val=None, y_val=None, verbose=False):
        if X_train.shape[0] == 0:
            raise ValueError("Training data cannot be empty")
        
        self.n_features = X_train.shape[1]
        if self.n_features != self.input_dim:
            raise ValueError(f"Expected {self.input_dim} features, got {self.n_features}")
        
        self.scaler = StandardScaler()
        X_train_scaled = self.scaler.fit_transform(X_train)
        
        X_train_tensor = self.torch.from_numpy(X_train_scaled).float().to(self.device)
        y_train_tensor = self.torch.from_numpy(y_train.reshape(-1, 1)).float().to(self.device)
        
        self.optimizer = self.torch.optim.Adam(self.model.parameters(), lr=self.learning_rate)
        self.criterion = self.nn.BCELoss()
        
        train_losses = []
        for epoch in range(self.epochs):
            epoch_loss = 0.0
            num_batches = 0
            
            for i in range(0, len(X_train_tensor), self.batch_size):
                batch_X = X_train_tensor[i:i+self.batch_size]
                batch_y = y_train_tensor[i:i+self.batch_size]
                
                self.optimizer.zero_grad()
                outputs = self.model(batch_X)
                loss = self.criterion(outputs, batch_y)
                loss.backward()
                self.optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
            
            avg_loss = epoch_loss / num_batches
            train_losses.append(avg_loss)
            
            if verbose and (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch+1}/{self.epochs}, Loss: {avg_loss:.4f}")
        
        self.is_trained = True
        
        y_train_pred_proba = self.predict_proba(X_train)
        train_auroc = roc_auc_score(y_train, y_train_pred_proba)
        
        if verbose:
            print(f"  Training complete:")
            print(f"    - Final Loss: {train_losses[-1]:.4f}")
            print(f"    - Train AUROC: {train_auroc:.4f}")
        
        return {'loss': train_losses[-1], 'auroc': train_auroc}
    
    def predict_proba(self, X):
        if not self.is_trained:
            raise ValueError("Model must be trained before making predictions")
        
        X_scaled = self.scaler.transform(X)
        X_tensor = self.torch.from_numpy(X_scaled).float().to(self.device)
        
        self.model.eval()
        with self.torch.no_grad():
            proba = self.model(X_tensor).cpu().numpy().flatten()
        
        return proba
    
    def predict(self, X, use_custom_threshold=True):
        proba = self.predict_proba(X)
        threshold = self.decision_threshold if use_custom_threshold else 0.5
        return (proba >= threshold).astype(int)
    
    def set_decision_threshold(self, threshold):
        if not 0.0 <= threshold <= 1.0:
            raise ValueError("Threshold must be between 0.0 and 1.0")
        self.decision_threshold = threshold
    
    def get_weights(self):
        """Extract flattened weights for federated averaging"""
        if not self.is_trained:
            raise ValueError("Model must be trained before getting weights")
        
        weights_list = []
        for param in self.model.parameters():
            weights_list.append(param.data.cpu().numpy().flatten())
        
        return np.concatenate(weights_list)
    
    def set_weights(self, weights):
        """Apply aggregated weights from federated server"""
        if not isinstance(weights, np.ndarray):
            raise ValueError("Weights must be a numpy array")
        
        offset = 0
        for param in self.model.parameters():
            param_size = param.data.cpu().numpy().size
            param_data = weights[offset:offset+param_size]
            param_data = param_data.reshape(param.data.shape)
            param.data = self.torch.from_numpy(param_data).float().to(self.device)
            offset += param_size
        
        self.is_trained = True
    
    def get_num_parameters(self):
        return sum(p.numel() for p in self.model.parameters())
    
    def evaluate(self, X_test, y_test, verbose=False):
        if not self.is_trained:
            raise ValueError("Model must be trained before evaluation")
        
        y_pred_proba = self.predict_proba(X_test)
        y_pred = self.predict(X_test)
        
        auroc = roc_auc_score(y_test, y_pred_proba)
        accuracy = accuracy_score(y_test, y_pred)
        precision = precision_score(y_test, y_pred, zero_division=0)
        recall = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        
        metrics = {
            'auroc': auroc,
            'accuracy': accuracy,
            'precision': precision,
            'recall': recall,
            'f1_score': f1,
            'confusion_matrix': cm
        }
        
        if verbose:
            print(f"MLP Evaluation:")
            print(f"  AUROC:     {auroc:.4f}")
            print(f"  Accuracy:  {accuracy:.4f}")
            print(f"  Precision: {precision:.4f}")
            print(f"  Recall:    {recall:.4f}")
            print(f"  F1-Score:  {f1:.4f}")
            print(f"  Confusion Matrix:\n{cm}")
        
        return metrics
    
    def reset(self):
        self.torch.manual_seed(self.random_state)
        self.model = self._build_network()
        self.model.to(self.device)
        self.is_trained = False
        self.n_features = None
        self.scaler = None

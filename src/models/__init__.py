"""Model module for federated healthcare ML

Provides logistic regression, random forest, XGBoost, and MLP models
with unified interfaces for training, prediction, and federated learning.
"""

from src.models.logistic_regression import LogisticRegressionModel
from src.models.random_forest import RandomForestModel
from src.models.xgboost_model import XGBoostModel
from src.models.mlp import MLPModel

MODEL_REGISTRY = {
    'logistic_regression': LogisticRegressionModel,
    'mlp': MLPModel,
    'random_forest': RandomForestModel,
    'xgboost': XGBoostModel,
}


def create_model(model_type: str, **kwargs):
    """Factory function to create models by type.
    
    Args:
        model_type: One of 'logistic_regression', 'mlp', 'random_forest', 'xgboost'
        **kwargs: Arguments passed to the model constructor
        
    Returns:
        Instantiated model with standard interface
        
    Raises:
        ValueError: If model_type not recognized
    """
    if model_type not in MODEL_REGISTRY:
        available = ', '.join(MODEL_REGISTRY.keys())
        raise ValueError(f"Unknown model type: {model_type}. Available: {available}")
    
    return MODEL_REGISTRY[model_type](**kwargs)


__all__ = [
    'LogisticRegressionModel',
    'RandomForestModel', 
    'XGBoostModel',
    'MLPModel',
    'MODEL_REGISTRY',
    'create_model'
]

"""
Time Series Transformer Analysis Package.

This package provides comprehensive tools for time series analysis using
Transformer neural networks, including data generation, model training,
visualization, and configuration management.
"""

__version__ = "1.0.0"
__author__ = "Time Series Analysis Team"
__email__ = "team@timeseries-analysis.com"

# Import main modules for easy access
from .data_generator import SyntheticDataGenerator, TimeSeriesConfig, create_sample_datasets
from .models.transformer_model import (
    TimeSeriesTransformer, 
    MultiStepTransformer, 
    ProbabilisticTransformer,
    create_model
)
from .training import train_transformer_model, ModelTrainer, TimeSeriesDataset
from .visualization import TimeSeriesVisualizer, InteractiveVisualizer
from .config import load_config, ConfigManager

__all__ = [
    # Data generation
    'SyntheticDataGenerator',
    'TimeSeriesConfig', 
    'create_sample_datasets',
    
    # Models
    'TimeSeriesTransformer',
    'MultiStepTransformer',
    'ProbabilisticTransformer',
    'create_model',
    
    # Training
    'train_transformer_model',
    'ModelTrainer',
    'TimeSeriesDataset',
    
    # Visualization
    'TimeSeriesVisualizer',
    'InteractiveVisualizer',
    
    # Configuration
    'load_config',
    'ConfigManager',
]

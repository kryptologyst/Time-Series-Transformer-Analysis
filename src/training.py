"""
Training module for time series transformer models.

This module provides comprehensive training utilities including data preparation,
model training, evaluation, and checkpoint management.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset, random_split
import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Optional, Any, Callable
import logging
from pathlib import Path
import json
from datetime import datetime
import matplotlib.pyplot as plt
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler, MinMaxScaler

from .models.transformer_model import TimeSeriesTransformer, create_model
from .data_generator import SyntheticDataGenerator, TimeSeriesConfig

logger = logging.getLogger(__name__)


class TimeSeriesDataset:
    """
    Dataset class for time series data preparation and preprocessing.
    """
    
    def __init__(self, 
                 data: np.ndarray,
                 sequence_length: int = 50,
                 forecast_horizon: int = 1,
                 scaler: Optional[Any] = None,
                 normalize: bool = True):
        """
        Initialize the time series dataset.
        
        Args:
            data: Time series data array
            sequence_length: Length of input sequences
            forecast_horizon: Number of future steps to predict
            scaler: Pre-fitted scaler (optional)
            normalize: Whether to normalize the data
        """
        self.data = data
        self.sequence_length = sequence_length
        self.forecast_horizon = forecast_horizon
        self.normalize = normalize
        
        # Initialize scaler
        if scaler is None and normalize:
            self.scaler = StandardScaler()
        else:
            self.scaler = scaler
        
        # Prepare data
        self._prepare_data()
    
    def _prepare_data(self) -> None:
        """Prepare the dataset by creating sequences and normalizing."""
        # Flatten data if multivariate
        if self.data.ndim > 1:
            self.data_flat = self.data.reshape(-1, self.data.shape[-1])
        else:
            self.data_flat = self.data.reshape(-1, 1)
        
        # Normalize data
        if self.normalize:
            self.data_scaled = self.scaler.fit_transform(self.data_flat)
        else:
            self.data_scaled = self.data_flat
        
        # Create sequences
        self.X, self.y = self._create_sequences(self.data_scaled)
        
        logger.info(f"Created dataset with {len(self.X)} sequences")
        logger.info(f"Input shape: {self.X.shape}, Target shape: {self.y.shape}")
    
    def _create_sequences(self, data: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Create input sequences and targets from time series data.
        
        Args:
            data: Normalized time series data
            
        Returns:
            Tuple of (X, y) arrays
        """
        X, y = [], []
        
        for i in range(len(data) - self.sequence_length - self.forecast_horizon + 1):
            X.append(data[i:i + self.sequence_length])
            y.append(data[i + self.sequence_length:i + self.sequence_length + self.forecast_horizon])
        
        return np.array(X), np.array(y)
    
    def inverse_transform(self, data: np.ndarray) -> np.ndarray:
        """
        Inverse transform normalized data back to original scale.
        
        Args:
            data: Normalized data
            
        Returns:
            Data in original scale
        """
        if self.normalize and self.scaler is not None:
            return self.scaler.inverse_transform(data)
        return data
    
    def get_dataloaders(self, 
                       batch_size: int = 32,
                       train_ratio: float = 0.7,
                       val_ratio: float = 0.15,
                       test_ratio: float = 0.15,
                       shuffle: bool = True) -> Tuple[DataLoader, DataLoader, DataLoader]:
        """
        Create train, validation, and test dataloaders.
        
        Args:
            batch_size: Batch size for dataloaders
            train_ratio: Ratio of data for training
            val_ratio: Ratio of data for validation
            test_ratio: Ratio of data for testing
            shuffle: Whether to shuffle the data
            
        Returns:
            Tuple of (train_loader, val_loader, test_loader)
        """
        # Calculate split sizes
        total_size = len(self.X)
        train_size = int(total_size * train_ratio)
        val_size = int(total_size * val_ratio)
        test_size = total_size - train_size - val_size
        
        # Create dataset
        dataset = TensorDataset(
            torch.FloatTensor(self.X),
            torch.FloatTensor(self.y)
        )
        
        # Split dataset
        train_dataset, val_dataset, test_dataset = random_split(
            dataset, [train_size, val_size, test_size]
        )
        
        # Create dataloaders
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
        
        return train_loader, val_loader, test_loader


class ModelTrainer:
    """
    Comprehensive trainer for time series transformer models.
    """
    
    def __init__(self, 
                 model: nn.Module,
                 device: str = "auto",
                 learning_rate: float = 0.001,
                 weight_decay: float = 1e-5,
                 scheduler: Optional[str] = None,
                 patience: int = 10,
                 min_delta: float = 1e-6):
        """
        Initialize the model trainer.
        
        Args:
            model: PyTorch model to train
            device: Device to use for training ("auto", "cpu", "cuda")
            learning_rate: Learning rate for optimizer
            weight_decay: Weight decay for regularization
            scheduler: Learning rate scheduler ("cosine", "step", "plateau")
            patience: Patience for early stopping
            min_delta: Minimum change for early stopping
        """
        self.model = model
        
        # Set device
        if device == "auto":
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)
        
        self.model.to(self.device)
        
        # Initialize optimizer
        self.optimizer = optim.Adam(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay
        )
        
        # Initialize scheduler
        self.scheduler = None
        if scheduler == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(self.optimizer, T_max=100)
        elif scheduler == "step":
            self.scheduler = optim.lr_scheduler.StepLR(self.optimizer, step_size=30, gamma=0.1)
        elif scheduler == "plateau":
            self.scheduler = optim.lr_scheduler.ReduceLROnPlateau(
                self.optimizer, mode='min', patience=5, factor=0.5
            )
        
        # Loss function
        self.criterion = nn.MSELoss()
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.best_val_loss = float('inf')
        self.patience_counter = 0
        self.patience = patience
        self.min_delta = min_delta
        
        logger.info(f"Initialized trainer on device: {self.device}")
    
    def train_epoch(self, train_loader: DataLoader) -> float:
        """
        Train the model for one epoch.
        
        Args:
            train_loader: Training data loader
            
        Returns:
            Average training loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        num_batches = 0
        
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(self.device)
            batch_y = batch_y.to(self.device)
            
            # Forward pass
            self.optimizer.zero_grad()
            outputs = self.model(batch_x)
            
            # Handle different output shapes
            if outputs.dim() > 1 and outputs.shape[-1] == batch_y.shape[-1]:
                loss = self.criterion(outputs, batch_y.squeeze())
            else:
                loss = self.criterion(outputs, batch_y.squeeze())
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
            
            self.optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
        
        return total_loss / num_batches
    
    def validate_epoch(self, val_loader: DataLoader) -> float:
        """
        Validate the model for one epoch.
        
        Args:
            val_loader: Validation data loader
            
        Returns:
            Average validation loss for the epoch
        """
        self.model.eval()
        total_loss = 0.0
        num_batches = 0
        
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                outputs = self.model(batch_x)
                
                if outputs.dim() > 1 and outputs.shape[-1] == batch_y.shape[-1]:
                    loss = self.criterion(outputs, batch_y.squeeze())
                else:
                    loss = self.criterion(outputs, batch_y.squeeze())
                
                total_loss += loss.item()
                num_batches += 1
        
        return total_loss / num_batches
    
    def train(self, 
              train_loader: DataLoader,
              val_loader: DataLoader,
              epochs: int = 100,
              save_best: bool = True,
              save_path: Optional[str] = None) -> Dict[str, List[float]]:
        """
        Train the model for multiple epochs.
        
        Args:
            train_loader: Training data loader
            val_loader: Validation data loader
            epochs: Number of epochs to train
            save_best: Whether to save the best model
            save_path: Path to save the best model
            
        Returns:
            Dictionary containing training history
        """
        logger.info(f"Starting training for {epochs} epochs")
        
        for epoch in range(epochs):
            # Training
            train_loss = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            
            # Validation
            val_loss = self.validate_epoch(val_loader)
            self.val_losses.append(val_loss)
            
            # Learning rate scheduling
            if self.scheduler is not None:
                if isinstance(self.scheduler, optim.lr_scheduler.ReduceLROnPlateau):
                    self.scheduler.step(val_loss)
                else:
                    self.scheduler.step()
            
            # Early stopping
            if val_loss < self.best_val_loss - self.min_delta:
                self.best_val_loss = val_loss
                self.patience_counter = 0
                
                if save_best and save_path:
                    self.save_model(save_path)
            else:
                self.patience_counter += 1
            
            # Logging
            if epoch % 10 == 0 or epoch == epochs - 1:
                logger.info(f"Epoch {epoch+1}/{epochs} - "
                           f"Train Loss: {train_loss:.6f}, "
                           f"Val Loss: {val_loss:.6f}, "
                           f"LR: {self.optimizer.param_groups[0]['lr']:.6f}")
            
            # Early stopping
            if self.patience_counter >= self.patience:
                logger.info(f"Early stopping at epoch {epoch+1}")
                break
        
        return {
            'train_losses': self.train_losses,
            'val_losses': self.val_losses
        }
    
    def evaluate(self, test_loader: DataLoader) -> Dict[str, float]:
        """
        Evaluate the model on test data.
        
        Args:
            test_loader: Test data loader
            
        Returns:
            Dictionary containing evaluation metrics
        """
        self.model.eval()
        predictions = []
        targets = []
        
        with torch.no_grad():
            for batch_x, batch_y in test_loader:
                batch_x = batch_x.to(self.device)
                batch_y = batch_y.to(self.device)
                
                outputs = self.model(batch_x)
                
                predictions.extend(outputs.cpu().numpy())
                targets.extend(batch_y.cpu().numpy())
        
        predictions = np.array(predictions)
        targets = np.array(targets)
        
        # Calculate metrics
        mse = mean_squared_error(targets, predictions)
        mae = mean_absolute_error(targets, predictions)
        rmse = np.sqrt(mse)
        r2 = r2_score(targets, predictions)
        
        metrics = {
            'mse': mse,
            'mae': mae,
            'rmse': rmse,
            'r2': r2
        }
        
        logger.info(f"Test Metrics - MSE: {mse:.6f}, MAE: {mae:.6f}, "
                   f"RMSE: {rmse:.6f}, R²: {r2:.6f}")
        
        return metrics
    
    def save_model(self, path: str) -> None:
        """
        Save the model and training state.
        
        Args:
            path: Path to save the model
        """
        save_dict = {
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'best_val_loss': self.best_val_loss,
            'model_config': self.model.__dict__
        }
        
        torch.save(save_dict, path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str) -> None:
        """
        Load a saved model and training state.
        
        Args:
            path: Path to load the model from
        """
        checkpoint = torch.load(path, map_location=self.device)
        
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.train_losses = checkpoint['train_losses']
        self.val_losses = checkpoint['val_losses']
        self.best_val_loss = checkpoint['best_val_loss']
        
        logger.info(f"Model loaded from {path}")


def train_transformer_model(data: np.ndarray,
                          model_config: Dict[str, Any],
                          training_config: Dict[str, Any],
                          save_path: Optional[str] = None) -> Tuple[nn.Module, Dict[str, Any]]:
    """
    Complete training pipeline for transformer models.
    
    Args:
        data: Time series data
        model_config: Model configuration parameters
        training_config: Training configuration parameters
        save_path: Path to save the trained model
        
    Returns:
        Tuple of (trained_model, training_results)
    """
    # Create dataset
    dataset = TimeSeriesDataset(
        data=data,
        sequence_length=model_config.get('sequence_length', 50),
        forecast_horizon=model_config.get('forecast_horizon', 1),
        normalize=training_config.get('normalize', True)
    )
    
    # Create dataloaders
    train_loader, val_loader, test_loader = dataset.get_dataloaders(
        batch_size=training_config.get('batch_size', 32),
        train_ratio=training_config.get('train_ratio', 0.7),
        val_ratio=training_config.get('val_ratio', 0.15),
        test_ratio=training_config.get('test_ratio', 0.15)
    )
    
    # Create model
    model = create_model(
        model_type=model_config.get('model_type', 'transformer'),
        input_dim=model_config.get('input_dim', 1),
        d_model=model_config.get('d_model', 64),
        nhead=model_config.get('nhead', 4),
        num_layers=model_config.get('num_layers', 2),
        dropout=model_config.get('dropout', 0.1)
    )
    
    # Create trainer
    trainer = ModelTrainer(
        model=model,
        device=training_config.get('device', 'auto'),
        learning_rate=training_config.get('learning_rate', 0.001),
        weight_decay=training_config.get('weight_decay', 1e-5),
        scheduler=training_config.get('scheduler', None),
        patience=training_config.get('patience', 10)
    )
    
    # Train model
    history = trainer.train(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=training_config.get('epochs', 100),
        save_best=True,
        save_path=save_path
    )
    
    # Evaluate model
    test_metrics = trainer.evaluate(test_loader)
    
    # Prepare results
    results = {
        'history': history,
        'test_metrics': test_metrics,
        'dataset': dataset,
        'trainer': trainer
    }
    
    return model, results


if __name__ == "__main__":
    # Example usage
    config = TimeSeriesConfig(length=1000, random_seed=42)
    generator = SyntheticDataGenerator(config)
    data = generator.generate_complex_series()
    
    model_config = {
        'sequence_length': 50,
        'forecast_horizon': 1,
        'input_dim': 1,
        'd_model': 64,
        'nhead': 4,
        'num_layers': 2,
        'dropout': 0.1
    }
    
    training_config = {
        'batch_size': 32,
        'epochs': 50,
        'learning_rate': 0.001,
        'patience': 10,
        'normalize': True
    }
    
    model, results = train_transformer_model(
        data=data,
        model_config=model_config,
        training_config=training_config
    )
    
    print("Training completed successfully!")
    print(f"Final test RMSE: {results['test_metrics']['rmse']:.6f}")

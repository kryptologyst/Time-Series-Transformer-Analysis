"""
Enhanced Transformer model for time series forecasting.

This module implements a modern Transformer architecture specifically designed
for time series forecasting with attention mechanisms, positional encoding,
and various improvements over the basic implementation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math
from typing import Tuple, Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """
    Positional encoding for Transformer models.
    
    Implements the sinusoidal positional encoding as described in
    "Attention Is All You Need" (Vaswani et al., 2017).
    """
    
    def __init__(self, d_model: int, max_len: int = 5000):
        """
        Initialize positional encoding.
        
        Args:
            d_model: Dimension of the model
            max_len: Maximum sequence length
        """
        super().__init__()
        
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * 
                           (-math.log(10000.0) / d_model))
        
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0).transpose(0, 1)
        
        self.register_buffer('pe', pe)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Add positional encoding to input.
        
        Args:
            x: Input tensor of shape (seq_len, batch_size, d_model)
            
        Returns:
            Tensor with positional encoding added
        """
        return x + self.pe[:x.size(0), :]


class TimeSeriesTransformer(nn.Module):
    """
    Enhanced Transformer model for time series forecasting.
    
    This model implements a Transformer encoder with several improvements:
    - Positional encoding for sequence awareness
    - Multi-head self-attention
    - Layer normalization and residual connections
    - Dropout for regularization
    - Configurable architecture
    """
    
    def __init__(self, 
                 input_dim: int = 1,
                 d_model: int = 64,
                 nhead: int = 4,
                 num_layers: int = 2,
                 dim_feedforward: int = 256,
                 dropout: float = 0.1,
                 max_seq_len: int = 1000,
                 output_dim: int = 1,
                 use_positional_encoding: bool = True):
        """
        Initialize the TimeSeriesTransformer model.
        
        Args:
            input_dim: Input feature dimension
            d_model: Model dimension (embedding size)
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            dim_feedforward: Feedforward network dimension
            dropout: Dropout probability
            max_seq_len: Maximum sequence length for positional encoding
            output_dim: Output dimension
            use_positional_encoding: Whether to use positional encoding
        """
        super().__init__()
        
        self.input_dim = input_dim
        self.d_model = d_model
        self.output_dim = output_dim
        self.use_positional_encoding = use_positional_encoding
        
        # Input projection
        self.input_projection = nn.Linear(input_dim, d_model)
        
        # Positional encoding
        if use_positional_encoding:
            self.pos_encoding = PositionalEncoding(d_model, max_seq_len)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True  # Pre-norm architecture
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output projection
        self.output_projection = nn.Linear(d_model, output_dim)
        
        # Dropout
        self.dropout = nn.Dropout(dropout)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self) -> None:
        """Initialize model weights."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the transformer.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            
        Returns:
            Output tensor of shape (batch_size, output_dim)
        """
        batch_size, seq_len, _ = x.shape
        
        # Input projection
        x = self.input_projection(x)  # (batch_size, seq_len, d_model)
        
        # Add positional encoding
        if self.use_positional_encoding:
            x = x.transpose(0, 1)  # (seq_len, batch_size, d_model)
            x = self.pos_encoding(x)
            x = x.transpose(0, 1)  # (batch_size, seq_len, d_model)
        
        # Apply dropout
        x = self.dropout(x)
        
        # Transformer encoder
        x = self.transformer(x)  # (batch_size, seq_len, d_model)
        
        # Use the last time step for prediction
        x = x[:, -1, :]  # (batch_size, d_model)
        
        # Output projection
        output = self.output_projection(x)  # (batch_size, output_dim)
        
        return output.squeeze(-1) if self.output_dim == 1 else output


class MultiStepTransformer(TimeSeriesTransformer):
    """
    Multi-step forecasting Transformer.
    
    Extends the base transformer to predict multiple future time steps
    instead of just the next value.
    """
    
    def __init__(self, 
                 input_dim: int = 1,
                 d_model: int = 64,
                 nhead: int = 4,
                 num_layers: int = 2,
                 dim_feedforward: int = 256,
                 dropout: float = 0.1,
                 max_seq_len: int = 1000,
                 forecast_horizon: int = 1,
                 **kwargs):
        """
        Initialize the MultiStepTransformer model.
        
        Args:
            input_dim: Input feature dimension
            d_model: Model dimension
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            dim_feedforward: Feedforward network dimension
            dropout: Dropout probability
            max_seq_len: Maximum sequence length
            forecast_horizon: Number of future steps to predict
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_seq_len=max_seq_len,
            output_dim=forecast_horizon,
            **kwargs
        )
        
        self.forecast_horizon = forecast_horizon
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for multi-step forecasting.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            
        Returns:
            Output tensor of shape (batch_size, forecast_horizon)
        """
        return super().forward(x)


class ProbabilisticTransformer(TimeSeriesTransformer):
    """
    Probabilistic Transformer for uncertainty quantification.
    
    Extends the base transformer to output both mean and variance
    for probabilistic forecasting.
    """
    
    def __init__(self, 
                 input_dim: int = 1,
                 d_model: int = 64,
                 nhead: int = 4,
                 num_layers: int = 2,
                 dim_feedforward: int = 256,
                 dropout: float = 0.1,
                 max_seq_len: int = 1000,
                 **kwargs):
        """
        Initialize the ProbabilisticTransformer model.
        
        Args:
            input_dim: Input feature dimension
            d_model: Model dimension
            nhead: Number of attention heads
            num_layers: Number of transformer layers
            dim_feedforward: Feedforward network dimension
            dropout: Dropout probability
            max_seq_len: Maximum sequence length
            **kwargs: Additional arguments passed to parent class
        """
        super().__init__(
            input_dim=input_dim,
            d_model=d_model,
            nhead=nhead,
            num_layers=num_layers,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            max_seq_len=max_seq_len,
            output_dim=2,  # Mean and variance
            **kwargs
        )
    
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for probabilistic forecasting.
        
        Args:
            x: Input tensor of shape (batch_size, seq_len, input_dim)
            
        Returns:
            Tuple of (mean, variance) tensors, each of shape (batch_size,)
        """
        output = super().forward(x)  # (batch_size, 2)
        mean = output[:, 0]
        variance = F.softplus(output[:, 1]) + 1e-6  # Ensure positive variance
        
        return mean, variance


class AttentionVisualizer:
    """
    Utility class for visualizing attention weights from the transformer.
    """
    
    @staticmethod
    def extract_attention_weights(model: TimeSeriesTransformer, 
                                x: torch.Tensor) -> torch.Tensor:
        """
        Extract attention weights from the transformer model.
        
        Args:
            model: Trained transformer model
            x: Input tensor
            
        Returns:
            Attention weights tensor
        """
        model.eval()
        with torch.no_grad():
            # Forward pass through the model
            batch_size, seq_len, _ = x.shape
            
            # Input projection
            x_proj = model.input_projection(x)
            
            # Add positional encoding if used
            if model.use_positional_encoding:
                x_proj = x_proj.transpose(0, 1)
                x_proj = model.pos_encoding(x_proj)
                x_proj = x_proj.transpose(0, 1)
            
            # Get attention weights from the first layer
            encoder_layer = model.transformer.layers[0]
            attn_output, attn_weights = encoder_layer.self_attn(
                x_proj, x_proj, x_proj, 
                need_weights=True, 
                average_attn_weights=False
            )
            
            return attn_weights


def create_model(model_type: str = "transformer", **kwargs) -> nn.Module:
    """
    Factory function to create different types of transformer models.
    
    Args:
        model_type: Type of model to create ("transformer", "multistep", "probabilistic")
        **kwargs: Model configuration parameters
        
    Returns:
        Initialized model instance
    """
    model_classes = {
        "transformer": TimeSeriesTransformer,
        "multistep": MultiStepTransformer,
        "probabilistic": ProbabilisticTransformer
    }
    
    if model_type not in model_classes:
        raise ValueError(f"Unknown model type: {model_type}. "
                        f"Available types: {list(model_classes.keys())}")
    
    return model_classes[model_type](**kwargs)


if __name__ == "__main__":
    # Example usage
    model = TimeSeriesTransformer(
        input_dim=1,
        d_model=64,
        nhead=4,
        num_layers=2,
        dropout=0.1
    )
    
    # Test with sample input
    batch_size, seq_len, input_dim = 32, 50, 1
    x = torch.randn(batch_size, seq_len, input_dim)
    
    output = model(x)
    print(f"Model output shape: {output.shape}")
    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

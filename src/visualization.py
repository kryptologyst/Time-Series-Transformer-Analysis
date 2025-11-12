"""
Comprehensive visualization module for time series analysis.

This module provides various plotting utilities for time series data,
model predictions, attention weights, and analysis results.
"""

import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
import torch
from typing import List, Dict, Optional, Tuple, Any, Union
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import logging

logger = logging.getLogger(__name__)

# Set style
plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


class TimeSeriesVisualizer:
    """
    Comprehensive visualization class for time series analysis.
    """
    
    def __init__(self, figsize: Tuple[int, int] = (12, 8)):
        """
        Initialize the visualizer.
        
        Args:
            figsize: Default figure size for matplotlib plots
        """
        self.figsize = figsize
        self.colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', 
                      '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22', '#17becf']
    
    def plot_time_series(self, 
                        data: Union[np.ndarray, pd.DataFrame, List[np.ndarray]],
                        labels: Optional[List[str]] = None,
                        title: str = "Time Series Plot",
                        xlabel: str = "Time",
                        ylabel: str = "Value",
                        figsize: Optional[Tuple[int, int]] = None,
                        save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot time series data.
        
        Args:
            data: Time series data (array, DataFrame, or list of arrays)
            labels: Labels for multiple series
            title: Plot title
            xlabel: X-axis label
            ylabel: Y-axis label
            figsize: Figure size
            save_path: Path to save the plot
            
        Returns:
            matplotlib Figure object
        """
        if figsize is None:
            figsize = self.figsize
        
        fig, ax = plt.subplots(figsize=figsize)
        
        if isinstance(data, pd.DataFrame):
            for i, column in enumerate(data.columns):
                ax.plot(data.index, data[column], 
                       label=column, color=self.colors[i % len(self.colors)])
        elif isinstance(data, list):
            for i, series in enumerate(data):
                label = labels[i] if labels and i < len(labels) else f"Series {i+1}"
                ax.plot(series, label=label, color=self.colors[i % len(self.colors)])
        else:
            ax.plot(data, label="Time Series", color=self.colors[0])
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel(xlabel, fontsize=12)
        ax.set_ylabel(ylabel, fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Plot saved to {save_path}")
        
        return fig
    
    def plot_forecast_comparison(self,
                                actual: np.ndarray,
                                predictions: np.ndarray,
                                train_size: Optional[int] = None,
                                title: str = "Forecast Comparison",
                                figsize: Optional[Tuple[int, int]] = None,
                                save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot actual vs predicted values with train/test split visualization.
        
        Args:
            actual: Actual time series values
            predictions: Predicted values
            train_size: Size of training data (for split visualization)
            title: Plot title
            figsize: Figure size
            save_path: Path to save the plot
            
        Returns:
            matplotlib Figure object
        """
        if figsize is None:
            figsize = self.figsize
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot actual data
        ax.plot(actual, label='Actual', color=self.colors[0], linewidth=2)
        
        # Plot predictions
        ax.plot(predictions, label='Predicted', color=self.colors[1], 
                linewidth=2, alpha=0.8)
        
        # Add train/test split line if specified
        if train_size is not None:
            ax.axvline(x=train_size, color='red', linestyle='--', 
                      alpha=0.7, label='Train/Test Split')
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel('Value', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Forecast plot saved to {save_path}")
        
        return fig
    
    def plot_training_history(self,
                             train_losses: List[float],
                             val_losses: List[float],
                             title: str = "Training History",
                             figsize: Optional[Tuple[int, int]] = None,
                             save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot training and validation loss curves.
        
        Args:
            train_losses: Training loss values
            val_losses: Validation loss values
            title: Plot title
            figsize: Figure size
            save_path: Path to save the plot
            
        Returns:
            matplotlib Figure object
        """
        if figsize is None:
            figsize = self.figsize
        
        fig, ax = plt.subplots(figsize=figsize)
        
        epochs = range(1, len(train_losses) + 1)
        ax.plot(epochs, train_losses, label='Training Loss', 
                color=self.colors[0], linewidth=2)
        ax.plot(epochs, val_losses, label='Validation Loss', 
                color=self.colors[1], linewidth=2)
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Epoch', fontsize=12)
        ax.set_ylabel('Loss', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        ax.set_yscale('log')
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Training history plot saved to {save_path}")
        
        return fig
    
    def plot_attention_weights(self,
                              attention_weights: torch.Tensor,
                              title: str = "Attention Weights",
                              figsize: Optional[Tuple[int, int]] = None,
                              save_path: Optional[str] = None) -> plt.Figure:
        """
        Visualize attention weights from transformer model.
        
        Args:
            attention_weights: Attention weights tensor
            title: Plot title
            figsize: Figure size
            save_path: Path to save the plot
            
        Returns:
            matplotlib Figure object
        """
        if figsize is None:
            figsize = (10, 8)
        
        # Convert to numpy and average across heads if needed
        if attention_weights.dim() > 2:
            attention_weights = attention_weights.mean(dim=0)  # Average across heads
        
        attention_matrix = attention_weights.cpu().numpy()
        
        fig, ax = plt.subplots(figsize=figsize)
        
        im = ax.imshow(attention_matrix, cmap='Blues', aspect='auto')
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Key Position', fontsize=12)
        ax.set_ylabel('Query Position', fontsize=12)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax)
        cbar.set_label('Attention Weight', fontsize=12)
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Attention weights plot saved to {save_path}")
        
        return fig
    
    def plot_residuals(self,
                      actual: np.ndarray,
                      predictions: np.ndarray,
                      title: str = "Residuals Analysis",
                      figsize: Optional[Tuple[int, int]] = None,
                      save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot residual analysis for model evaluation.
        
        Args:
            actual: Actual values
            predictions: Predicted values
            title: Plot title
            figsize: Figure size
            save_path: Path to save the plot
            
        Returns:
            matplotlib Figure object
        """
        if figsize is None:
            figsize = (15, 5)
        
        residuals = actual - predictions
        
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # Residuals over time
        axes[0].plot(residuals, color=self.colors[0])
        axes[0].set_title('Residuals Over Time')
        axes[0].set_xlabel('Time')
        axes[0].set_ylabel('Residuals')
        axes[0].grid(True, alpha=0.3)
        axes[0].axhline(y=0, color='red', linestyle='--', alpha=0.7)
        
        # Residuals histogram
        axes[1].hist(residuals, bins=30, color=self.colors[1], alpha=0.7)
        axes[1].set_title('Residuals Distribution')
        axes[1].set_xlabel('Residuals')
        axes[1].set_ylabel('Frequency')
        axes[1].grid(True, alpha=0.3)
        
        # Q-Q plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[2])
        axes[2].set_title('Q-Q Plot')
        axes[2].grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Residuals plot saved to {save_path}")
        
        return fig
    
    def plot_decomposition(self,
                          data: np.ndarray,
                          period: int = 50,
                          title: str = "Time Series Decomposition",
                          figsize: Optional[Tuple[int, int]] = None,
                          save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot time series decomposition (trend, seasonal, residual).
        
        Args:
            data: Time series data
            period: Seasonal period
            title: Plot title
            figsize: Figure size
            save_path: Path to save the plot
            
        Returns:
            matplotlib Figure object
        """
        if figsize is None:
            figsize = (12, 10)
        
        # Simple decomposition using moving averages
        from scipy import signal
        
        # Trend (using moving average)
        trend = np.convolve(data, np.ones(period)/period, mode='same')
        
        # Detrended data
        detrended = data - trend
        
        # Seasonal component (simplified)
        seasonal = signal.detrend(detrended)
        residual = detrended - seasonal
        
        fig, axes = plt.subplots(4, 1, figsize=figsize, sharex=True)
        
        # Original data
        axes[0].plot(data, color=self.colors[0], linewidth=2)
        axes[0].set_title('Original')
        axes[0].grid(True, alpha=0.3)
        
        # Trend
        axes[1].plot(trend, color=self.colors[1], linewidth=2)
        axes[1].set_title('Trend')
        axes[1].grid(True, alpha=0.3)
        
        # Seasonal
        axes[2].plot(seasonal, color=self.colors[2], linewidth=2)
        axes[2].set_title('Seasonal')
        axes[2].grid(True, alpha=0.3)
        
        # Residual
        axes[3].plot(residual, color=self.colors[3], linewidth=2)
        axes[3].set_title('Residual')
        axes[3].set_xlabel('Time')
        axes[3].grid(True, alpha=0.3)
        
        plt.suptitle(title, fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Decomposition plot saved to {save_path}")
        
        return fig
    
    def plot_anomaly_detection(self,
                              data: np.ndarray,
                              anomaly_indices: List[int],
                              title: str = "Anomaly Detection",
                              figsize: Optional[Tuple[int, int]] = None,
                              save_path: Optional[str] = None) -> plt.Figure:
        """
        Plot time series with detected anomalies highlighted.
        
        Args:
            data: Time series data
            anomaly_indices: List of anomaly indices
            title: Plot title
            figsize: Figure size
            save_path: Path to save the plot
            
        Returns:
            matplotlib Figure object
        """
        if figsize is None:
            figsize = self.figsize
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Plot normal data
        ax.plot(data, color=self.colors[0], linewidth=1, alpha=0.7, label='Normal')
        
        # Highlight anomalies
        if anomaly_indices:
            anomaly_data = data[anomaly_indices]
            ax.scatter(anomaly_indices, anomaly_data, 
                      color=self.colors[1], s=50, zorder=5, label='Anomalies')
        
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.set_xlabel('Time', fontsize=12)
        ax.set_ylabel('Value', fontsize=12)
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_path:
            fig.savefig(save_path, dpi=300, bbox_inches='tight')
            logger.info(f"Anomaly detection plot saved to {save_path}")
        
        return fig


class InteractiveVisualizer:
    """
    Interactive visualization using Plotly for web-based exploration.
    """
    
    def __init__(self):
        """Initialize the interactive visualizer."""
        self.colors = px.colors.qualitative.Set1
    
    def create_interactive_forecast(self,
                                   actual: np.ndarray,
                                   predictions: np.ndarray,
                                   train_size: Optional[int] = None,
                                   title: str = "Interactive Forecast") -> go.Figure:
        """
        Create interactive forecast plot using Plotly.
        
        Args:
            actual: Actual time series values
            predictions: Predicted values
            train_size: Size of training data
            title: Plot title
            
        Returns:
            Plotly Figure object
        """
        fig = go.Figure()
        
        # Add actual data
        fig.add_trace(go.Scatter(
            y=actual,
            mode='lines',
            name='Actual',
            line=dict(color=self.colors[0], width=2)
        ))
        
        # Add predictions
        fig.add_trace(go.Scatter(
            y=predictions,
            mode='lines',
            name='Predicted',
            line=dict(color=self.colors[1], width=2, dash='dash')
        ))
        
        # Add train/test split line
        if train_size is not None:
            fig.add_vline(
                x=train_size,
                line_dash="dash",
                line_color="red",
                annotation_text="Train/Test Split"
            )
        
        fig.update_layout(
            title=title,
            xaxis_title="Time",
            yaxis_title="Value",
            hovermode='x unified',
            template="plotly_white"
        )
        
        return fig
    
    def create_attention_heatmap(self,
                                attention_weights: torch.Tensor,
                                title: str = "Attention Weights Heatmap") -> go.Figure:
        """
        Create interactive attention weights heatmap.
        
        Args:
            attention_weights: Attention weights tensor
            title: Plot title
            
        Returns:
            Plotly Figure object
        """
        # Convert to numpy and average across heads if needed
        if attention_weights.dim() > 2:
            attention_weights = attention_weights.mean(dim=0)
        
        attention_matrix = attention_weights.cpu().numpy()
        
        fig = go.Figure(data=go.Heatmap(
            z=attention_matrix,
            colorscale='Blues',
            showscale=True
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title="Key Position",
            yaxis_title="Query Position",
            template="plotly_white"
        )
        
        return fig


def create_dashboard(data: Dict[str, Any],
                    predictions: Dict[str, np.ndarray],
                    metrics: Dict[str, float]) -> None:
    """
    Create a comprehensive dashboard with multiple visualizations.
    
    Args:
        data: Dictionary containing various datasets
        predictions: Dictionary containing model predictions
        metrics: Dictionary containing evaluation metrics
    """
    visualizer = TimeSeriesVisualizer()
    
    # Create subplots
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Plot 1: Original time series
    axes[0, 0].plot(data['train'], label='Training', color='blue')
    axes[0, 0].plot(data['test'], label='Test', color='red')
    axes[0, 0].set_title('Time Series Data')
    axes[0, 0].legend()
    axes[0, 0].grid(True, alpha=0.3)
    
    # Plot 2: Forecast comparison
    axes[0, 1].plot(data['test'], label='Actual', color='blue')
    axes[0, 1].plot(predictions['test'], label='Predicted', color='red')
    axes[0, 1].set_title('Forecast Comparison')
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Plot 3: Residuals
    residuals = data['test'] - predictions['test']
    axes[1, 0].plot(residuals, color='green')
    axes[1, 0].axhline(y=0, color='red', linestyle='--')
    axes[1, 0].set_title('Residuals')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Plot 4: Metrics
    metric_names = list(metrics.keys())
    metric_values = list(metrics.values())
    axes[1, 1].bar(metric_names, metric_values, color='orange')
    axes[1, 1].set_title('Model Metrics')
    axes[1, 1].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    # Example usage
    visualizer = TimeSeriesVisualizer()
    
    # Generate sample data
    np.random.seed(42)
    t = np.linspace(0, 10, 1000)
    data = np.sin(t) + 0.1 * np.random.randn(1000)
    
    # Create sample predictions
    predictions = data + 0.05 * np.random.randn(1000)
    
    # Plot time series
    visualizer.plot_time_series(data, title="Sample Time Series")
    
    # Plot forecast comparison
    visualizer.plot_forecast_comparison(
        data, predictions, train_size=700, 
        title="Sample Forecast Comparison"
    )
    
    # Plot residuals
    visualizer.plot_residuals(data, predictions, title="Sample Residuals Analysis")
    
    plt.show()

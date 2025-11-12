"""
Data generation module for creating realistic synthetic time series data.

This module provides utilities for generating various types of synthetic time series
data including trends, seasonality, noise, and complex patterns for testing and
demonstration purposes.
"""

import numpy as np
import pandas as pd
from typing import Tuple, Dict, List, Optional, Union
from dataclasses import dataclass
from scipy import signal
import logging

logger = logging.getLogger(__name__)


@dataclass
class TimeSeriesConfig:
    """Configuration class for time series generation parameters."""
    
    length: int = 1000
    frequency: float = 0.1
    amplitude: float = 1.0
    noise_level: float = 0.1
    trend_slope: float = 0.001
    seasonal_period: int = 50
    seasonal_amplitude: float = 0.5
    anomaly_probability: float = 0.02
    anomaly_magnitude: float = 3.0
    random_seed: Optional[int] = 42


class SyntheticDataGenerator:
    """
    Generator for creating realistic synthetic time series data.
    
    This class provides methods to generate various types of synthetic time series
    including sine waves, trends, seasonality, noise, and anomalies for testing
    time series analysis and forecasting models.
    """
    
    def __init__(self, config: TimeSeriesConfig):
        """
        Initialize the data generator with configuration.
        
        Args:
            config: TimeSeriesConfig object containing generation parameters
        """
        self.config = config
        if config.random_seed is not None:
            np.random.seed(config.random_seed)
    
    def generate_sine_wave(self) -> np.ndarray:
        """
        Generate a sine wave time series with noise.
        
        Returns:
            numpy array containing the generated sine wave data
        """
        t = np.linspace(0, self.config.length / 10, self.config.length)
        sine_wave = self.config.amplitude * np.sin(self.config.frequency * t)
        noise = self.config.noise_level * np.random.randn(self.config.length)
        return sine_wave + noise
    
    def generate_trend_series(self) -> np.ndarray:
        """
        Generate a time series with linear trend and noise.
        
        Returns:
            numpy array containing the generated trend data
        """
        t = np.arange(self.config.length)
        trend = self.config.trend_slope * t
        noise = self.config.noise_level * np.random.randn(self.config.length)
        return trend + noise
    
    def generate_seasonal_series(self) -> np.ndarray:
        """
        Generate a time series with seasonal patterns.
        
        Returns:
            numpy array containing the generated seasonal data
        """
        t = np.arange(self.config.length)
        seasonal = self.config.seasonal_amplitude * np.sin(2 * np.pi * t / self.config.seasonal_period)
        noise = self.config.noise_level * np.random.randn(self.config.length)
        return seasonal + noise
    
    def generate_complex_series(self) -> np.ndarray:
        """
        Generate a complex time series with trend, seasonality, and noise.
        
        Returns:
            numpy array containing the generated complex data
        """
        t = np.arange(self.config.length)
        
        # Trend component
        trend = self.config.trend_slope * t
        
        # Seasonal component
        seasonal = self.config.seasonal_amplitude * np.sin(2 * np.pi * t / self.config.seasonal_period)
        
        # Additional higher frequency component
        high_freq = 0.3 * np.sin(2 * np.pi * t / 10)
        
        # Noise component
        noise = self.config.noise_level * np.random.randn(self.config.length)
        
        return trend + seasonal + high_freq + noise
    
    def add_anomalies(self, series: np.ndarray) -> Tuple[np.ndarray, List[int]]:
        """
        Add anomalies to a time series.
        
        Args:
            series: Input time series data
            
        Returns:
            Tuple containing (modified series with anomalies, list of anomaly indices)
        """
        series_copy = series.copy()
        anomaly_indices = []
        
        for i in range(len(series)):
            if np.random.random() < self.config.anomaly_probability:
                anomaly_magnitude = self.config.anomaly_magnitude * np.random.randn()
                series_copy[i] += anomaly_magnitude
                anomaly_indices.append(i)
        
        return series_copy, anomaly_indices
    
    def generate_stock_like_series(self) -> np.ndarray:
        """
        Generate a stock price-like time series with random walk behavior.
        
        Returns:
            numpy array containing the generated stock-like data
        """
        returns = np.random.normal(0.001, 0.02, self.config.length)  # Daily returns
        prices = np.cumsum(returns) + 100  # Starting price of 100
        return prices
    
    def generate_energy_demand_series(self) -> np.ndarray:
        """
        Generate an energy demand-like time series with daily and weekly patterns.
        
        Returns:
            numpy array containing the generated energy demand data
        """
        t = np.arange(self.config.length)
        
        # Daily pattern (24-hour cycle)
        daily_pattern = 50 + 30 * np.sin(2 * np.pi * t / 24)
        
        # Weekly pattern (7-day cycle)
        weekly_pattern = 10 * np.sin(2 * np.pi * t / (24 * 7))
        
        # Random walk component
        random_walk = np.cumsum(np.random.normal(0, 2, self.config.length))
        
        # Noise
        noise = self.config.noise_level * 10 * np.random.randn(self.config.length)
        
        return daily_pattern + weekly_pattern + random_walk + noise
    
    def generate_multivariate_series(self, n_features: int = 3) -> np.ndarray:
        """
        Generate multivariate time series data.
        
        Args:
            n_features: Number of features/dimensions in the time series
            
        Returns:
            numpy array of shape (length, n_features) containing multivariate data
        """
        series_list = []
        
        for i in range(n_features):
            # Generate different types of series for each feature
            if i == 0:
                feature_data = self.generate_complex_series()
            elif i == 1:
                feature_data = self.generate_seasonal_series()
            else:
                feature_data = self.generate_trend_series()
            
            series_list.append(feature_data)
        
        return np.column_stack(series_list)
    
    def create_dataframe(self, series: np.ndarray, 
                        start_date: str = '2020-01-01',
                        freq: str = 'H') -> pd.DataFrame:
        """
        Convert time series array to pandas DataFrame with datetime index.
        
        Args:
            series: Time series data array
            start_date: Start date for the time series
            freq: Frequency of the time series ('H' for hourly, 'D' for daily, etc.)
            
        Returns:
            pandas DataFrame with datetime index
        """
        if series.ndim == 1:
            df = pd.DataFrame({'value': series})
        else:
            df = pd.DataFrame(series, columns=[f'feature_{i}' for i in range(series.shape[1])])
        
        df.index = pd.date_range(start=start_date, periods=len(series), freq=freq)
        return df


def create_sample_datasets() -> Dict[str, pd.DataFrame]:
    """
    Create a collection of sample datasets for demonstration.
    
    Returns:
        Dictionary containing different types of sample datasets
    """
    config = TimeSeriesConfig(length=1000, random_seed=42)
    generator = SyntheticDataGenerator(config)
    
    datasets = {}
    
    # Generate different types of series
    datasets['sine_wave'] = generator.create_dataframe(generator.generate_sine_wave())
    datasets['trend'] = generator.create_dataframe(generator.generate_trend_series())
    datasets['seasonal'] = generator.create_dataframe(generator.generate_seasonal_series())
    datasets['complex'] = generator.create_dataframe(generator.generate_complex_series())
    datasets['stock_like'] = generator.create_dataframe(generator.generate_stock_like_series())
    datasets['energy_demand'] = generator.create_dataframe(generator.generate_energy_demand_series())
    
    # Add anomalies to complex series
    complex_series, anomaly_indices = generator.add_anomalies(generator.generate_complex_series())
    datasets['complex_with_anomalies'] = generator.create_dataframe(complex_series)
    datasets['anomaly_indices'] = pd.DataFrame({'indices': anomaly_indices})
    
    # Multivariate series
    multivariate_data = generator.generate_multivariate_series(n_features=3)
    datasets['multivariate'] = generator.create_dataframe(multivariate_data)
    
    logger.info(f"Generated {len(datasets)} sample datasets")
    return datasets


if __name__ == "__main__":
    # Example usage
    config = TimeSeriesConfig(length=500, random_seed=42)
    generator = SyntheticDataGenerator(config)
    
    # Generate and display sample data
    sample_data = generator.generate_complex_series()
    df = generator.create_dataframe(sample_data)
    
    print("Sample generated time series:")
    print(df.head())
    print(f"\nData shape: {df.shape}")
    print(f"Date range: {df.index.min()} to {df.index.max()}")

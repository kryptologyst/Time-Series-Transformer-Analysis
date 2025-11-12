"""
Unit tests for data generation module.
"""

import pytest
import numpy as np
import pandas as pd
from src.data_generator import (
    SyntheticDataGenerator, 
    TimeSeriesConfig, 
    create_sample_datasets
)


class TestTimeSeriesConfig:
    """Test TimeSeriesConfig class."""
    
    def test_default_config(self):
        """Test default configuration values."""
        config = TimeSeriesConfig()
        assert config.length == 1000
        assert config.frequency == 0.1
        assert config.amplitude == 1.0
        assert config.noise_level == 0.1
        assert config.random_seed == 42
    
    def test_custom_config(self):
        """Test custom configuration values."""
        config = TimeSeriesConfig(
            length=500,
            frequency=0.2,
            amplitude=2.0,
            noise_level=0.05,
            random_seed=123
        )
        assert config.length == 500
        assert config.frequency == 0.2
        assert config.amplitude == 2.0
        assert config.noise_level == 0.05
        assert config.random_seed == 123


class TestSyntheticDataGenerator:
    """Test SyntheticDataGenerator class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.config = TimeSeriesConfig(length=100, random_seed=42)
        self.generator = SyntheticDataGenerator(self.config)
    
    def test_initialization(self):
        """Test generator initialization."""
        assert self.generator.config == self.config
        assert isinstance(self.generator, SyntheticDataGenerator)
    
    def test_generate_sine_wave(self):
        """Test sine wave generation."""
        data = self.generator.generate_sine_wave()
        
        assert isinstance(data, np.ndarray)
        assert len(data) == self.config.length
        assert data.dtype == np.float64
        
        # Check that it's roughly sinusoidal
        assert np.min(data) >= -1.5  # Should be around -1 to 1 + noise
        assert np.max(data) <= 1.5
    
    def test_generate_trend_series(self):
        """Test trend series generation."""
        data = self.generator.generate_trend_series()
        
        assert isinstance(data, np.ndarray)
        assert len(data) == self.config.length
        
        # Check that it has an upward trend
        assert data[-1] > data[0]
    
    def test_generate_seasonal_series(self):
        """Test seasonal series generation."""
        data = self.generator.generate_seasonal_series()
        
        assert isinstance(data, np.ndarray)
        assert len(data) == self.config.length
        
        # Check periodicity (rough check)
        period = self.config.seasonal_period
        if len(data) >= 2 * period:
            # Compare values at same phase
            diff = abs(data[0] - data[period])
            assert diff < 1.0  # Should be similar due to periodicity
    
    def test_generate_complex_series(self):
        """Test complex series generation."""
        data = self.generator.generate_complex_series()
        
        assert isinstance(data, np.ndarray)
        assert len(data) == self.config.length
        
        # Should have both trend and seasonality
        assert len(data) > 0
        assert not np.all(data == data[0])  # Not constant
    
    def test_generate_stock_like_series(self):
        """Test stock-like series generation."""
        data = self.generator.generate_stock_like_series()
        
        assert isinstance(data, np.ndarray)
        assert len(data) == self.config.length
        
        # Should start around 100
        assert abs(data[0] - 100) < 10
    
    def test_generate_energy_demand_series(self):
        """Test energy demand series generation."""
        data = self.generator.generate_energy_demand_series()
        
        assert isinstance(data, np.ndarray)
        assert len(data) == self.config.length
        
        # Should have reasonable values
        assert np.min(data) > -1000  # Not too negative
        assert np.max(data) < 1000   # Not too large
    
    def test_add_anomalies(self):
        """Test anomaly addition."""
        original_data = np.random.randn(100)
        data_with_anomalies, anomaly_indices = self.generator.add_anomalies(original_data)
        
        assert isinstance(data_with_anomalies, np.ndarray)
        assert isinstance(anomaly_indices, list)
        assert len(data_with_anomalies) == len(original_data)
        
        # Check that anomalies were added
        if anomaly_indices:
            assert len(anomaly_indices) > 0
            # Anomalies should be different from original
            for idx in anomaly_indices:
                assert data_with_anomalies[idx] != original_data[idx]
    
    def test_generate_multivariate_series(self):
        """Test multivariate series generation."""
        n_features = 3
        data = self.generator.generate_multivariate_series(n_features=n_features)
        
        assert isinstance(data, np.ndarray)
        assert data.shape == (self.config.length, n_features)
        assert data.ndim == 2
    
    def test_create_dataframe(self):
        """Test DataFrame creation."""
        data = self.generator.generate_sine_wave()
        df = self.generator.create_dataframe(data)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == len(data)
        assert 'value' in df.columns
        assert isinstance(df.index, pd.DatetimeIndex)
    
    def test_create_dataframe_multivariate(self):
        """Test DataFrame creation for multivariate data."""
        data = self.generator.generate_multivariate_series(n_features=3)
        df = self.generator.create_dataframe(data)
        
        assert isinstance(df, pd.DataFrame)
        assert len(df) == len(data)
        assert df.shape[1] == 3
        assert all(col.startswith('feature_') for col in df.columns)


class TestCreateSampleDatasets:
    """Test create_sample_datasets function."""
    
    def test_create_sample_datasets(self):
        """Test sample dataset creation."""
        datasets = create_sample_datasets()
        
        assert isinstance(datasets, dict)
        assert len(datasets) > 0
        
        # Check that we have expected dataset types
        expected_types = [
            'sine_wave', 'trend', 'seasonal', 'complex',
            'stock_like', 'energy_demand', 'complex_with_anomalies',
            'multivariate'
        ]
        
        for dataset_type in expected_types:
            assert dataset_type in datasets
        
        # Check that datasets are DataFrames
        for name, dataset in datasets.items():
            if name != 'anomaly_indices':  # This is a special case
                assert isinstance(dataset, pd.DataFrame)
                assert len(dataset) > 0


class TestDataGeneratorIntegration:
    """Integration tests for data generator."""
    
    def test_reproducibility(self):
        """Test that data generation is reproducible with same seed."""
        config1 = TimeSeriesConfig(random_seed=42)
        config2 = TimeSeriesConfig(random_seed=42)
        
        generator1 = SyntheticDataGenerator(config1)
        generator2 = SyntheticDataGenerator(config2)
        
        data1 = generator1.generate_sine_wave()
        data2 = generator2.generate_sine_wave()
        
        np.testing.assert_array_equal(data1, data2)
    
    def test_different_seeds_produce_different_data(self):
        """Test that different seeds produce different data."""
        config1 = TimeSeriesConfig(random_seed=42)
        config2 = TimeSeriesConfig(random_seed=123)
        
        generator1 = SyntheticDataGenerator(config1)
        generator2 = SyntheticDataGenerator(config2)
        
        data1 = generator1.generate_sine_wave()
        data2 = generator2.generate_sine_wave()
        
        assert not np.array_equal(data1, data2)
    
    def test_data_statistics(self):
        """Test that generated data has reasonable statistics."""
        config = TimeSeriesConfig(length=1000, random_seed=42)
        generator = SyntheticDataGenerator(config)
        
        data = generator.generate_complex_series()
        
        # Check basic statistics
        assert not np.isnan(data).any()
        assert not np.isinf(data).any()
        assert np.std(data) > 0  # Has variation
        assert len(np.unique(data)) > 1  # Not all same values


if __name__ == "__main__":
    pytest.main([__file__])

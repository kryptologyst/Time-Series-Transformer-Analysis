# Time Series Transformer Analysis

A comprehensive Python project for time series analysis using Transformer neural networks. This project demonstrates modern deep learning approaches to time series forecasting with a focus on Transformer architectures originally designed for natural language processing.

## Features

- **Modern Transformer Architecture**: Implementation of Transformer models specifically designed for time series forecasting
- **Comprehensive Data Generation**: Synthetic time series data with trends, seasonality, noise, and anomalies
- **Interactive Web Interface**: Streamlit-based dashboard for data exploration and model training
- **Advanced Visualization**: Multiple plotting utilities for analysis and results visualization
- **Configuration Management**: YAML-based configuration system with logging
- **Multiple Model Types**: Standard, multi-step, and probabilistic forecasting models
- **Professional Code Structure**: Clean, modular codebase with type hints and documentation

## Project Structure

```
├── src/                          # Source code
│   ├── data_generator.py         # Synthetic data generation
│   ├── models/
│   │   └── transformer_model.py  # Transformer model implementations
│   ├── training.py               # Training utilities
│   ├── visualization.py          # Plotting and visualization
│   └── config.py                 # Configuration management
├── config/
│   └── config.yaml              # Configuration file
├── data/                        # Data storage
├── models/                      # Saved models
├── notebooks/                   # Jupyter notebooks
├── tests/                       # Unit tests
├── logs/                        # Log files
├── results/                     # Analysis results
├── plots/                       # Generated plots
├── app.py                       # Streamlit web application
├── requirements.txt             # Python dependencies
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- pip package manager

### Setup

1. Clone the repository:
```bash
git clone https://github.com/kryptologyst/Time-Series-Transformer-Analysis.git
cd Time-Series-Transformer-Analysis
```

2. Create a virtual environment (recommended):
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Web Interface (Recommended)

Launch the interactive Streamlit application:

```bash
streamlit run app.py
```

This will open a web interface in your browser where you can:
- Generate different types of synthetic time series data
- Configure model parameters
- Train transformer models
- Visualize results and analysis

### 2. Command Line Usage

#### Basic Training Example

```python
from src.data_generator import SyntheticDataGenerator, TimeSeriesConfig
from src.training import train_transformer_model

# Generate synthetic data
config = TimeSeriesConfig(length=1000, random_seed=42)
generator = SyntheticDataGenerator(config)
data = generator.generate_complex_series()

# Configure model and training
model_config = {
    'sequence_length': 50,
    'd_model': 64,
    'nhead': 4,
    'num_layers': 2,
    'dropout': 0.1
}

training_config = {
    'batch_size': 32,
    'epochs': 100,
    'learning_rate': 0.001,
    'patience': 10
}

# Train model
model, results = train_transformer_model(
    data=data,
    model_config=model_config,
    training_config=training_config
)

print(f"Test RMSE: {results['test_metrics']['rmse']:.6f}")
```

#### Data Generation

```python
from src.data_generator import SyntheticDataGenerator, TimeSeriesConfig

# Create generator with custom configuration
config = TimeSeriesConfig(
    length=1000,
    noise_level=0.1,
    seasonal_period=50,
    random_seed=42
)
generator = SyntheticDataGenerator(config)

# Generate different types of data
sine_data = generator.generate_sine_wave()
trend_data = generator.generate_trend_series()
seasonal_data = generator.generate_seasonal_series()
complex_data = generator.generate_complex_series()
stock_data = generator.generate_stock_like_series()
energy_data = generator.generate_energy_demand_series()

# Add anomalies
data_with_anomalies, anomaly_indices = generator.add_anomalies(complex_data)

# Create DataFrame with datetime index
df = generator.create_dataframe(complex_data, start_date='2020-01-01', freq='H')
```

#### Visualization

```python
from src.visualization import TimeSeriesVisualizer

visualizer = TimeSeriesVisualizer()

# Plot time series
visualizer.plot_time_series(data, title="Time Series Data")

# Plot forecast comparison
visualizer.plot_forecast_comparison(actual, predictions, title="Forecast Results")

# Plot training history
visualizer.plot_training_history(train_losses, val_losses)

# Plot residuals analysis
visualizer.plot_residuals(actual, predictions)

# Plot time series decomposition
visualizer.plot_decomposition(data, period=50)
```

## Model Types

### 1. Standard Transformer
Basic transformer model for single-step forecasting:
```python
from src.models.transformer_model import create_model

model = create_model(
    model_type="transformer",
    input_dim=1,
    d_model=64,
    nhead=4,
    num_layers=2
)
```

### 2. Multi-Step Transformer
Transformer for multi-step forecasting:
```python
model = create_model(
    model_type="multistep",
    forecast_horizon=5,  # Predict 5 future steps
    input_dim=1,
    d_model=64,
    nhead=4,
    num_layers=2
)
```

### 3. Probabilistic Transformer
Transformer with uncertainty quantification:
```python
model = create_model(
    model_type="probabilistic",
    input_dim=1,
    d_model=64,
    nhead=4,
    num_layers=2
)

# Returns mean and variance
mean, variance = model(input_data)
```

## Configuration

The project uses YAML configuration files for easy customization. Edit `config/config.yaml` to modify:

- Data generation parameters
- Model architecture settings
- Training hyperparameters
- Visualization options
- Logging configuration

Example configuration:
```yaml
data:
  length: 1000
  noise_level: 0.1
  seasonal_period: 50

model:
  d_model: 64
  nhead: 4
  num_layers: 2
  dropout: 0.1

training:
  batch_size: 32
  epochs: 100
  learning_rate: 0.001
  patience: 10
```

## Advanced Usage

### Custom Data Loading

```python
import pandas as pd
from src.training import TimeSeriesDataset

# Load your own data
df = pd.read_csv('your_data.csv')
data = df['value'].values

# Create dataset
dataset = TimeSeriesDataset(
    data=data,
    sequence_length=50,
    forecast_horizon=1,
    normalize=True
)

# Get dataloaders
train_loader, val_loader, test_loader = dataset.get_dataloaders(
    batch_size=32,
    train_ratio=0.7,
    val_ratio=0.15,
    test_ratio=0.15
)
```

### Attention Visualization

```python
from src.models.transformer_model import AttentionVisualizer

# Extract attention weights
visualizer = AttentionVisualizer()
attention_weights = visualizer.extract_attention_weights(model, input_data)

# Plot attention heatmap
visualizer.plot_attention_weights(attention_weights)
```

### Model Saving and Loading

```python
from src.training import ModelTrainer

# Save model
trainer = ModelTrainer(model)
trainer.save_model('models/best_model.pth')

# Load model
trainer.load_model('models/best_model.pth')
```

## Testing

Run the test suite:

```bash
pytest tests/
```

Run with coverage:

```bash
pytest --cov=src tests/
```

## Development

### Code Formatting

```bash
black src/
flake8 src/
mypy src/
```

### Adding New Features

1. Create new modules in the `src/` directory
2. Add type hints and docstrings
3. Write unit tests in `tests/`
4. Update configuration if needed
5. Update documentation

## Performance Tips

1. **GPU Acceleration**: The models automatically use CUDA if available
2. **Batch Size**: Increase batch size for better GPU utilization
3. **Sequence Length**: Longer sequences may improve performance but increase memory usage
4. **Model Size**: Larger models (more layers, heads) may improve accuracy but require more resources

## Troubleshooting

### Common Issues

1. **CUDA Out of Memory**: Reduce batch size or model size
2. **Slow Training**: Check if GPU is being used, consider reducing sequence length
3. **Poor Performance**: Try different model configurations or data preprocessing

### Logging

Check log files in the `logs/` directory for detailed information about training progress and errors.

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- Transformer architecture from "Attention Is All You Need" (Vaswani et al., 2017)
- PyTorch team for the deep learning framework
- Streamlit team for the web interface framework
- Contributors to the open-source libraries used in this project

## References

1. Vaswani, A., et al. (2017). "Attention is all you need." Advances in neural information processing systems.
2. Wu, H., et al. (2021). "Autoformer: Decomposition transformers with auto-correlation for long-term series forecasting." Advances in Neural Information Processing Systems.
3. Zhou, H., et al. (2021). "Informer: Beyond efficient transformer for long sequence time-series forecasting." Proceedings of the AAAI Conference on Artificial Intelligence.
# Time-Series-Transformer-Analysis

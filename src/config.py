"""
Configuration management module.

This module provides utilities for loading and managing configuration
settings from YAML files and environment variables.
"""

import yaml
import os
from pathlib import Path
from typing import Dict, Any, Optional
import logging
from dataclasses import dataclass, field
from datetime import datetime

logger = logging.getLogger(__name__)


@dataclass
class DataConfig:
    """Configuration for data generation."""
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


@dataclass
class ModelConfig:
    """Configuration for transformer model."""
    input_dim: int = 1
    d_model: int = 64
    nhead: int = 4
    num_layers: int = 2
    dim_feedforward: int = 256
    dropout: float = 0.1
    max_seq_len: int = 1000
    output_dim: int = 1
    use_positional_encoding: bool = True
    model_type: str = "transformer"


@dataclass
class TrainingConfig:
    """Configuration for model training."""
    sequence_length: int = 50
    forecast_horizon: int = 1
    batch_size: int = 32
    epochs: int = 100
    learning_rate: float = 0.001
    weight_decay: float = 1e-5
    scheduler: Optional[str] = None
    patience: int = 10
    min_delta: float = 1e-6
    normalize: bool = True
    train_ratio: float = 0.7
    val_ratio: float = 0.15
    test_ratio: float = 0.15
    device: str = "auto"


@dataclass
class VisualizationConfig:
    """Configuration for visualization."""
    figsize: list = field(default_factory=lambda: [12, 8])
    dpi: int = 300
    style: str = "seaborn-v0_8"
    colors: list = field(default_factory=lambda: [
        "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
        "#8c564b", "#e377c2", "#7f7f7f", "#bcbd22", "#17becf"
    ])


@dataclass
class LoggingConfig:
    """Configuration for logging."""
    level: str = "INFO"
    format: str = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    file: str = "logs/transformer_analysis.log"
    max_bytes: int = 10485760  # 10MB
    backup_count: int = 5


@dataclass
class PathsConfig:
    """Configuration for file paths."""
    data_dir: str = "data"
    models_dir: str = "models"
    logs_dir: str = "logs"
    results_dir: str = "results"
    plots_dir: str = "plots"


@dataclass
class AppConfig:
    """Configuration for Streamlit app."""
    page_title: str = "Time Series Transformer Analysis"
    page_icon: str = "📈"
    layout: str = "wide"
    initial_sidebar_state: str = "expanded"
    theme: Dict[str, str] = field(default_factory=lambda: {
        "primary_color": "#1f77b4",
        "background_color": "#ffffff",
        "secondary_background_color": "#f0f2f6",
        "text_color": "#262730"
    })


@dataclass
class Config:
    """Main configuration class."""
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    visualization: VisualizationConfig = field(default_factory=VisualizationConfig)
    logging: LoggingConfig = field(default_factory=LoggingConfig)
    paths: PathsConfig = field(default_factory=PathsConfig)
    app: AppConfig = field(default_factory=AppConfig)
    
    def __post_init__(self):
        """Post-initialization setup."""
        self._create_directories()
    
    def _create_directories(self) -> None:
        """Create necessary directories."""
        directories = [
            self.paths.data_dir,
            self.paths.models_dir,
            self.paths.logs_dir,
            self.paths.results_dir,
            self.paths.plots_dir
        ]
        
        for directory in directories:
            Path(directory).mkdir(parents=True, exist_ok=True)


class ConfigManager:
    """
    Configuration manager for loading and managing settings.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize the configuration manager.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = config_path or "config/config.yaml"
        self.config = self._load_config()
    
    def _load_config(self) -> Config:
        """
        Load configuration from YAML file.
        
        Returns:
            Config object with loaded settings
        """
        try:
            with open(self.config_path, 'r') as file:
                config_dict = yaml.safe_load(file)
            
            # Convert nested dictionaries to dataclass instances
            config = Config(
                data=DataConfig(**config_dict.get('data', {})),
                model=ModelConfig(**config_dict.get('model', {})),
                training=TrainingConfig(**config_dict.get('training', {})),
                visualization=VisualizationConfig(**config_dict.get('visualization', {})),
                logging=LoggingConfig(**config_dict.get('logging', {})),
                paths=PathsConfig(**config_dict.get('paths', {})),
                app=AppConfig(**config_dict.get('app', {}))
            )
            
            logger.info(f"Configuration loaded from {self.config_path}")
            return config
            
        except FileNotFoundError:
            logger.warning(f"Configuration file {self.config_path} not found. Using defaults.")
            return Config()
        except yaml.YAMLError as e:
            logger.error(f"Error parsing YAML configuration: {e}")
            return Config()
        except Exception as e:
            logger.error(f"Error loading configuration: {e}")
            return Config()
    
    def save_config(self, output_path: Optional[str] = None) -> None:
        """
        Save current configuration to YAML file.
        
        Args:
            output_path: Path to save configuration
        """
        output_path = output_path or f"config/config_{datetime.now().strftime('%Y%m%d_%H%M%S')}.yaml"
        
        config_dict = {
            'data': self.config.data.__dict__,
            'model': self.config.model.__dict__,
            'training': self.config.training.__dict__,
            'visualization': self.config.visualization.__dict__,
            'logging': self.config.logging.__dict__,
            'paths': self.config.paths.__dict__,
            'app': self.config.app.__dict__
        }
        
        try:
            with open(output_path, 'w') as file:
                yaml.dump(config_dict, file, default_flow_style=False, indent=2)
            logger.info(f"Configuration saved to {output_path}")
        except Exception as e:
            logger.error(f"Error saving configuration: {e}")
    
    def update_config(self, section: str, **kwargs) -> None:
        """
        Update configuration section with new values.
        
        Args:
            section: Configuration section to update
            **kwargs: New configuration values
        """
        if hasattr(self.config, section):
            section_config = getattr(self.config, section)
            for key, value in kwargs.items():
                if hasattr(section_config, key):
                    setattr(section_config, key, value)
                    logger.info(f"Updated {section}.{key} = {value}")
                else:
                    logger.warning(f"Unknown configuration key: {section}.{key}")
        else:
            logger.error(f"Unknown configuration section: {section}")
    
    def get_config(self) -> Config:
        """
        Get the current configuration.
        
        Returns:
            Current configuration object
        """
        return self.config
    
    def reload_config(self) -> None:
        """Reload configuration from file."""
        self.config = self._load_config()
        logger.info("Configuration reloaded")


def setup_logging(config: LoggingConfig) -> None:
    """
    Setup logging configuration.
    
    Args:
        config: Logging configuration
    """
    # Create logs directory if it doesn't exist
    log_file_path = Path(config.file)
    log_file_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Configure logging
    logging.basicConfig(
        level=getattr(logging, config.level.upper()),
        format=config.format,
        handlers=[
            logging.FileHandler(config.file),
            logging.StreamHandler()
        ]
    )
    
    # Add rotating file handler if specified
    if config.max_bytes > 0:
        from logging.handlers import RotatingFileHandler
        file_handler = RotatingFileHandler(
            config.file,
            maxBytes=config.max_bytes,
            backupCount=config.backup_count
        )
        file_handler.setFormatter(logging.Formatter(config.format))
        logging.getLogger().addHandler(file_handler)
    
    logger.info("Logging configured successfully")


def load_config(config_path: Optional[str] = None) -> Config:
    """
    Convenience function to load configuration.
    
    Args:
        config_path: Path to configuration file
        
    Returns:
        Loaded configuration object
    """
    manager = ConfigManager(config_path)
    config = manager.get_config()
    
    # Setup logging
    setup_logging(config.logging)
    
    return config


if __name__ == "__main__":
    # Example usage
    config = load_config()
    
    print("Current Configuration:")
    print(f"Data length: {config.data.length}")
    print(f"Model dimension: {config.model.d_model}")
    print(f"Training epochs: {config.training.epochs}")
    print(f"Logging level: {config.logging.level}")
    
    # Update configuration
    manager = ConfigManager()
    manager.update_config('training', epochs=200, learning_rate=0.0005)
    
    print("\nUpdated Configuration:")
    print(f"Training epochs: {manager.get_config().training.epochs}")
    print(f"Learning rate: {manager.get_config().training.learning_rate}")

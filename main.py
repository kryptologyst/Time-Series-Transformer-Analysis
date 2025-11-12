#!/usr/bin/env python3
"""
Main script for Time Series Transformer Analysis.

This script demonstrates the complete workflow of the project including
data generation, model training, evaluation, and visualization.
"""

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import torch
import matplotlib.pyplot as plt

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.data_generator import SyntheticDataGenerator, TimeSeriesConfig
from src.models.transformer_model import create_model
from src.training import train_transformer_model
from src.visualization import TimeSeriesVisualizer
from src.config import load_config, setup_logging

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


def main():
    """Main function to run the complete analysis pipeline."""
    
    # Parse command line arguments
    parser = argparse.ArgumentParser(description='Time Series Transformer Analysis')
    parser.add_argument('--data-type', type=str, default='complex',
                       choices=['sine_wave', 'trend', 'seasonal', 'complex', 'stock_like', 'energy_demand'],
                       help='Type of synthetic data to generate')
    parser.add_argument('--data-length', type=int, default=1000,
                       help='Length of generated time series')
    parser.add_argument('--model-type', type=str, default='transformer',
                       choices=['transformer', 'multistep', 'probabilistic'],
                       help='Type of transformer model')
    parser.add_argument('--epochs', type=int, default=50,
                       help='Number of training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                       help='Batch size for training')
    parser.add_argument('--learning-rate', type=float, default=0.001,
                       help='Learning rate for training')
    parser.add_argument('--sequence-length', type=int, default=50,
                       help='Input sequence length')
    parser.add_argument('--d-model', type=int, default=64,
                       help='Model dimension')
    parser.add_argument('--nhead', type=int, default=4,
                       help='Number of attention heads')
    parser.add_argument('--num-layers', type=int, default=2,
                       help='Number of transformer layers')
    parser.add_argument('--noise-level', type=float, default=0.1,
                       help='Noise level in generated data')
    parser.add_argument('--random-seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--save-plots', action='store_true',
                       help='Save generated plots')
    parser.add_argument('--save-model', action='store_true',
                       help='Save trained model')
    parser.add_argument('--config', type=str, default='config/config.yaml',
                       help='Path to configuration file')
    
    args = parser.parse_args()
    
    # Set random seeds
    np.random.seed(args.random_seed)
    torch.manual_seed(args.random_seed)
    
    logger.info("Starting Time Series Transformer Analysis")
    logger.info(f"Configuration: {args}")
    
    # Load configuration
    try:
        config = load_config(args.config)
        logger.info("Configuration loaded successfully")
    except Exception as e:
        logger.warning(f"Could not load configuration: {e}. Using defaults.")
        config = None
    
    # Create output directories
    os.makedirs('data', exist_ok=True)
    os.makedirs('models', exist_ok=True)
    os.makedirs('plots', exist_ok=True)
    os.makedirs('results', exist_ok=True)
    
    # Step 1: Generate synthetic data
    logger.info("Step 1: Generating synthetic data")
    
    data_config = TimeSeriesConfig(
        length=args.data_length,
        noise_level=args.noise_level,
        random_seed=args.random_seed
    )
    
    generator = SyntheticDataGenerator(data_config)
    
    # Generate data based on type
    if args.data_type == 'sine_wave':
        data = generator.generate_sine_wave()
    elif args.data_type == 'trend':
        data = generator.generate_trend_series()
    elif args.data_type == 'seasonal':
        data = generator.generate_seasonal_series()
    elif args.data_type == 'complex':
        data = generator.generate_complex_series()
    elif args.data_type == 'stock_like':
        data = generator.generate_stock_like_series()
    elif args.data_type == 'energy_demand':
        data = generator.generate_energy_demand_series()
    
    logger.info(f"Generated {len(data)} data points of type '{args.data_type}'")
    
    # Step 2: Visualize data
    logger.info("Step 2: Visualizing generated data")
    
    visualizer = TimeSeriesVisualizer()
    
    # Plot original data
    fig = visualizer.plot_time_series(
        data[:200],  # Show first 200 points for clarity
        title=f"Generated {args.data_type.replace('_', ' ').title()} Time Series"
    )
    
    if args.save_plots:
        fig.savefig('plots/generated_data.png', dpi=300, bbox_inches='tight')
        logger.info("Data plot saved to plots/generated_data.png")
    
    # Step 3: Configure and train model
    logger.info("Step 3: Training transformer model")
    
    model_config = {
        'sequence_length': args.sequence_length,
        'forecast_horizon': 1 if args.model_type != 'multistep' else 5,
        'input_dim': 1,
        'd_model': args.d_model,
        'nhead': args.nhead,
        'num_layers': args.num_layers,
        'dropout': 0.1,
        'model_type': args.model_type
    }
    
    training_config = {
        'batch_size': args.batch_size,
        'epochs': args.epochs,
        'learning_rate': args.learning_rate,
        'patience': 10,
        'normalize': True
    }
    
    # Train model
    model, results = train_transformer_model(
        data=data,
        model_config=model_config,
        training_config=training_config
    )
    
    logger.info("Model training completed")
    
    # Step 4: Evaluate model
    logger.info("Step 4: Evaluating model performance")
    
    test_metrics = results['test_metrics']
    logger.info(f"Test RMSE: {test_metrics['rmse']:.6f}")
    logger.info(f"Test MAE: {test_metrics['mae']:.6f}")
    logger.info(f"Test R²: {test_metrics['r2']:.6f}")
    
    # Step 5: Visualize results
    logger.info("Step 5: Creating visualizations")
    
    # Plot training history
    fig_history = visualizer.plot_training_history(
        results['history']['train_losses'],
        results['history']['val_losses'],
        title="Training History"
    )
    
    if args.save_plots:
        fig_history.savefig('plots/training_history.png', dpi=300, bbox_inches='tight')
        logger.info("Training history plot saved")
    
    # Generate predictions for visualization
    dataset = results['dataset']
    _, _, test_loader = dataset.get_dataloaders()
    
    model.eval()
    predictions = []
    actuals = []
    
    with torch.no_grad():
        for batch_x, batch_y in test_loader:
            pred = model(batch_x)
            predictions.extend(pred.cpu().numpy())
            actuals.extend(batch_y.cpu().numpy())
    
    predictions = np.array(predictions)
    actuals = np.array(actuals)
    
    # Plot forecast comparison
    fig_forecast = visualizer.plot_forecast_comparison(
        actuals.flatten(),
        predictions.flatten(),
        title="Forecast Comparison"
    )
    
    if args.save_plots:
        fig_forecast.savefig('plots/forecast_comparison.png', dpi=300, bbox_inches='tight')
        logger.info("Forecast comparison plot saved")
    
    # Plot residuals
    fig_residuals = visualizer.plot_residuals(
        actuals.flatten(),
        predictions.flatten(),
        title="Residuals Analysis"
    )
    
    if args.save_plots:
        fig_residuals.savefig('plots/residuals_analysis.png', dpi=300, bbox_inches='tight')
        logger.info("Residuals analysis plot saved")
    
    # Step 6: Save results
    logger.info("Step 6: Saving results")
    
    # Save model if requested
    if args.save_model:
        model_path = f'models/{args.model_type}_model.pth'
        torch.save(model.state_dict(), model_path)
        logger.info(f"Model saved to {model_path}")
    
    # Save results summary
    import json
    results_summary = {
        'args': vars(args),
        'model_config': model_config,
        'training_config': training_config,
        'test_metrics': test_metrics,
        'training_history': {
            'final_train_loss': results['history']['train_losses'][-1],
            'final_val_loss': results['history']['val_losses'][-1],
            'best_val_loss': min(results['history']['val_losses']),
            'total_epochs': len(results['history']['train_losses'])
        }
    }
    
    results_path = 'results/analysis_results.json'
    with open(results_path, 'w') as f:
        json.dump(results_summary, f, indent=2)
    
    logger.info(f"Results saved to {results_path}")
    
    # Step 7: Display summary
    logger.info("Step 7: Analysis Summary")
    logger.info("=" * 50)
    logger.info(f"Data Type: {args.data_type}")
    logger.info(f"Data Length: {len(data)}")
    logger.info(f"Model Type: {args.model_type}")
    logger.info(f"Training Epochs: {len(results['history']['train_losses'])}")
    logger.info(f"Final Training Loss: {results['history']['train_losses'][-1]:.6f}")
    logger.info(f"Final Validation Loss: {results['history']['val_losses'][-1]:.6f}")
    logger.info(f"Best Validation Loss: {min(results['history']['val_losses']):.6f}")
    logger.info(f"Test RMSE: {test_metrics['rmse']:.6f}")
    logger.info(f"Test MAE: {test_metrics['mae']:.6f}")
    logger.info(f"Test R²: {test_metrics['r2']:.6f}")
    logger.info("=" * 50)
    
    logger.info("Analysis completed successfully!")
    
    # Show plots if not saving
    if not args.save_plots:
        plt.show()


if __name__ == "__main__":
    main()

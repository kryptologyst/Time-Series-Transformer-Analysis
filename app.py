"""
Streamlit web application for time series analysis with Transformers.

This application provides an interactive interface for exploring time series data,
training transformer models, and visualizing results.
"""

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
import torch
import logging
from pathlib import Path
import sys
import os

# Add src to path
sys.path.append(str(Path(__file__).parent / "src"))

from src.data_generator import SyntheticDataGenerator, TimeSeriesConfig, create_sample_datasets
from src.models.transformer_model import create_model
from src.training import train_transformer_model, TimeSeriesDataset
from src.visualization import TimeSeriesVisualizer, InteractiveVisualizer

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Page configuration
st.set_page_config(
    page_title="Time Series Transformer Analysis",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .sidebar-header {
        font-size: 1.2rem;
        color: #1f77b4;
        margin-bottom: 1rem;
    }
</style>
""", unsafe_allow_html=True)

def main():
    """Main application function."""
    
    # Header
    st.markdown('<h1 class="main-header">📈 Time Series Transformer Analysis</h1>', 
                unsafe_allow_html=True)
    
    # Sidebar
    with st.sidebar:
        st.markdown('<h2 class="sidebar-header">⚙️ Configuration</h2>', 
                    unsafe_allow_html=True)
        
        # Data generation parameters
        st.subheader("📊 Data Generation")
        data_type = st.selectbox(
            "Data Type",
            ["sine_wave", "trend", "seasonal", "complex", "stock_like", "energy_demand"],
            help="Type of synthetic data to generate"
        )
        
        data_length = st.slider("Data Length", 100, 2000, 1000, 50)
        noise_level = st.slider("Noise Level", 0.0, 1.0, 0.1, 0.01)
        random_seed = st.number_input("Random Seed", 0, 1000, 42)
        
        # Model parameters
        st.subheader("🤖 Model Configuration")
        model_type = st.selectbox(
            "Model Type",
            ["transformer", "multistep", "probabilistic"],
            help="Type of transformer model"
        )
        
        sequence_length = st.slider("Sequence Length", 10, 100, 50, 5)
        d_model = st.selectbox("Model Dimension", [32, 64, 128, 256], index=1)
        nhead = st.selectbox("Number of Heads", [2, 4, 8, 16], index=1)
        num_layers = st.slider("Number of Layers", 1, 6, 2, 1)
        dropout = st.slider("Dropout Rate", 0.0, 0.5, 0.1, 0.05)
        
        # Training parameters
        st.subheader("🏋️ Training Configuration")
        epochs = st.slider("Epochs", 10, 200, 50, 10)
        batch_size = st.selectbox("Batch Size", [16, 32, 64, 128], index=1)
        learning_rate = st.slider("Learning Rate", 0.0001, 0.01, 0.001, 0.0001, format="%.4f")
        patience = st.slider("Early Stopping Patience", 5, 50, 10, 5)
    
    # Main content
    tab1, tab2, tab3, tab4 = st.tabs(["📊 Data Explorer", "🤖 Model Training", "📈 Results", "📋 Analysis"])
    
    with tab1:
        st.header("📊 Data Explorer")
        
        # Generate data
        config = TimeSeriesConfig(
            length=data_length,
            noise_level=noise_level,
            random_seed=random_seed
        )
        generator = SyntheticDataGenerator(config)
        
        # Generate selected data type
        if data_type == "sine_wave":
            data = generator.generate_sine_wave()
        elif data_type == "trend":
            data = generator.generate_trend_series()
        elif data_type == "seasonal":
            data = generator.generate_seasonal_series()
        elif data_type == "complex":
            data = generator.generate_complex_series()
        elif data_type == "stock_like":
            data = generator.generate_stock_like_series()
        elif data_type == "energy_demand":
            data = generator.generate_energy_demand_series()
        
        # Create DataFrame
        df = generator.create_dataframe(data)
        
        # Display data info
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Data Points", len(data))
        with col2:
            st.metric("Mean", f"{np.mean(data):.4f}")
        with col3:
            st.metric("Std Dev", f"{np.std(data):.4f}")
        with col4:
            st.metric("Min/Max", f"{np.min(data):.2f}/{np.max(data):.2f}")
        
        # Plot data
        fig = go.Figure()
        fig.add_trace(go.Scatter(
            y=data,
            mode='lines',
            name='Time Series',
            line=dict(color='#1f77b4', width=2)
        ))
        fig.update_layout(
            title=f"{data_type.replace('_', ' ').title()} Time Series",
            xaxis_title="Time",
            yaxis_title="Value",
            height=400,
            template="plotly_white"
        )
        st.plotly_chart(fig, use_container_width=True)
        
        # Data statistics
        st.subheader("📈 Data Statistics")
        st.dataframe(df.describe())
        
        # Show raw data
        if st.checkbox("Show Raw Data"):
            st.dataframe(df.head(100))
    
    with tab2:
        st.header("🤖 Model Training")
        
        if st.button("🚀 Start Training", type="primary"):
            with st.spinner("Training model..."):
                # Prepare model configuration
                model_config = {
                    'sequence_length': sequence_length,
                    'forecast_horizon': 1,
                    'input_dim': 1,
                    'd_model': d_model,
                    'nhead': nhead,
                    'num_layers': num_layers,
                    'dropout': dropout,
                    'model_type': model_type
                }
                
                training_config = {
                    'batch_size': batch_size,
                    'epochs': epochs,
                    'learning_rate': learning_rate,
                    'patience': patience,
                    'normalize': True
                }
                
                # Train model
                model, results = train_transformer_model(
                    data=data,
                    model_config=model_config,
                    training_config=training_config
                )
                
                # Store results in session state
                st.session_state.model = model
                st.session_state.results = results
                st.session_state.data = data
                st.session_state.model_config = model_config
                
                st.success("✅ Training completed successfully!")
                
                # Display training metrics
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Final Train Loss", f"{results['history']['train_losses'][-1]:.6f}")
                with col2:
                    st.metric("Final Val Loss", f"{results['history']['val_losses'][-1]:.6f}")
                with col3:
                    st.metric("Test RMSE", f"{results['test_metrics']['rmse']:.6f}")
                with col4:
                    st.metric("Test R²", f"{results['test_metrics']['r2']:.6f}")
    
    with tab3:
        st.header("📈 Results")
        
        if 'results' in st.session_state:
            results = st.session_state.results
            data = st.session_state.data
            
            # Training history
            st.subheader("📊 Training History")
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=results['history']['train_losses'],
                mode='lines',
                name='Training Loss',
                line=dict(color='#1f77b4', width=2)
            ))
            fig.add_trace(go.Scatter(
                y=results['history']['val_losses'],
                mode='lines',
                name='Validation Loss',
                line=dict(color='#ff7f0e', width=2)
            ))
            fig.update_layout(
                title="Training and Validation Loss",
                xaxis_title="Epoch",
                yaxis_title="Loss",
                yaxis_type="log",
                height=400,
                template="plotly_white"
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Model evaluation
            st.subheader("🎯 Model Evaluation")
            metrics = results['test_metrics']
            
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric("MSE", f"{metrics['mse']:.6f}")
            with col2:
                st.metric("MAE", f"{metrics['mae']:.6f}")
            with col3:
                st.metric("RMSE", f"{metrics['rmse']:.6f}")
            with col4:
                st.metric("R² Score", f"{metrics['r2']:.6f}")
            
            # Generate predictions for visualization
            dataset = results['dataset']
            model = st.session_state.model
            model.eval()
            
            # Get test data
            _, _, test_loader = dataset.get_dataloaders()
            
            predictions = []
            actuals = []
            
            with torch.no_grad():
                for batch_x, batch_y in test_loader:
                    pred = model(batch_x)
                    predictions.extend(pred.cpu().numpy())
                    actuals.extend(batch_y.cpu().numpy())
            
            predictions = np.array(predictions)
            actuals = np.array(actuals)
            
            # Forecast comparison
            st.subheader("🔮 Forecast Comparison")
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                y=actuals.flatten(),
                mode='lines',
                name='Actual',
                line=dict(color='#1f77b4', width=2)
            ))
            fig.add_trace(go.Scatter(
                y=predictions.flatten(),
                mode='lines',
                name='Predicted',
                line=dict(color='#ff7f0e', width=2, dash='dash')
            ))
            fig.update_layout(
                title="Actual vs Predicted Values",
                xaxis_title="Time",
                yaxis_title="Value",
                height=400,
                template="plotly_white"
            )
            st.plotly_chart(fig, use_container_width=True)
            
            # Residuals analysis
            st.subheader("📉 Residuals Analysis")
            residuals = actuals.flatten() - predictions.flatten()
            
            col1, col2 = st.columns(2)
            
            with col1:
                fig = go.Figure()
                fig.add_trace(go.Scatter(
                    y=residuals,
                    mode='lines',
                    name='Residuals',
                    line=dict(color='#2ca02c', width=1)
                ))
                fig.add_hline(y=0, line_dash="dash", line_color="red")
                fig.update_layout(
                    title="Residuals Over Time",
                    xaxis_title="Time",
                    yaxis_title="Residuals",
                    height=300,
                    template="plotly_white"
                )
                st.plotly_chart(fig, use_container_width=True)
            
            with col2:
                fig = go.Figure()
                fig.add_trace(go.Histogram(
                    x=residuals,
                    nbinsx=30,
                    name='Residuals Distribution',
                    marker_color='#2ca02c'
                ))
                fig.update_layout(
                    title="Residuals Distribution",
                    xaxis_title="Residuals",
                    yaxis_title="Frequency",
                    height=300,
                    template="plotly_white"
                )
                st.plotly_chart(fig, use_container_width=True)
        
        else:
            st.info("👆 Please train a model first in the 'Model Training' tab.")
    
    with tab4:
        st.header("📋 Analysis")
        
        if 'results' in st.session_state:
            st.subheader("🔍 Model Analysis")
            
            # Model architecture info
            model = st.session_state.model
            total_params = sum(p.numel() for p in model.parameters())
            trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Total Parameters", f"{total_params:,}")
            with col2:
                st.metric("Trainable Parameters", f"{trainable_params:,}")
            
            # Model configuration
            st.subheader("⚙️ Model Configuration")
            config_df = pd.DataFrame([
                {"Parameter": "Model Type", "Value": st.session_state.model_config['model_type']},
                {"Parameter": "Sequence Length", "Value": st.session_state.model_config['sequence_length']},
                {"Parameter": "Model Dimension", "Value": st.session_state.model_config['d_model']},
                {"Parameter": "Number of Heads", "Value": st.session_state.model_config['nhead']},
                {"Parameter": "Number of Layers", "Value": st.session_state.model_config['num_layers']},
                {"Parameter": "Dropout Rate", "Value": st.session_state.model_config['dropout']},
            ])
            st.dataframe(config_df, use_container_width=True)
            
            # Performance summary
            st.subheader("📊 Performance Summary")
            results = st.session_state.results
            metrics = results['test_metrics']
            
            performance_df = pd.DataFrame([
                {"Metric": "Mean Squared Error", "Value": f"{metrics['mse']:.6f}"},
                {"Metric": "Mean Absolute Error", "Value": f"{metrics['mae']:.6f}"},
                {"Metric": "Root Mean Squared Error", "Value": f"{metrics['rmse']:.6f}"},
                {"Metric": "R² Score", "Value": f"{metrics['r2']:.6f}"},
            ])
            st.dataframe(performance_df, use_container_width=True)
            
            # Download results
            st.subheader("💾 Download Results")
            
            # Create results summary
            summary = {
                "model_config": st.session_state.model_config,
                "test_metrics": metrics,
                "training_history": {
                    "final_train_loss": results['history']['train_losses'][-1],
                    "final_val_loss": results['history']['val_losses'][-1],
                    "total_epochs": len(results['history']['train_losses'])
                }
            }
            
            import json
            json_str = json.dumps(summary, indent=2)
            st.download_button(
                label="📥 Download Results (JSON)",
                data=json_str,
                file_name="transformer_results.json",
                mime="application/json"
            )
        
        else:
            st.info("👆 Please train a model first in the 'Model Training' tab.")
    
    # Footer
    st.markdown("---")
    st.markdown(
        "<div style='text-align: center; color: #666;'>"
        "Built with ❤️ using Streamlit, PyTorch, and Plotly"
        "</div>",
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()

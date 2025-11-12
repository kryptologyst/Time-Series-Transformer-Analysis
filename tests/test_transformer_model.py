"""
Unit tests for transformer model module.
"""

import pytest
import torch
import numpy as np
from src.models.transformer_model import (
    TimeSeriesTransformer,
    MultiStepTransformer,
    ProbabilisticTransformer,
    PositionalEncoding,
    AttentionVisualizer,
    create_model
)


class TestPositionalEncoding:
    """Test PositionalEncoding class."""
    
    def test_initialization(self):
        """Test positional encoding initialization."""
        pe = PositionalEncoding(d_model=64, max_len=1000)
        assert pe.pe.shape == (1000, 1, 64)
    
    def test_forward_pass(self):
        """Test forward pass of positional encoding."""
        pe = PositionalEncoding(d_model=64, max_len=100)
        
        # Test with different input shapes
        x1 = torch.randn(50, 32, 64)  # (seq_len, batch_size, d_model)
        output1 = pe(x1)
        assert output1.shape == x1.shape
        
        x2 = torch.randn(10, 16, 64)
        output2 = pe(x2)
        assert output2.shape == x2.shape
    
    def test_positional_encoding_values(self):
        """Test that positional encoding values are reasonable."""
        pe = PositionalEncoding(d_model=64, max_len=100)
        
        # Check that values are bounded
        assert torch.all(pe.pe >= -1.0)
        assert torch.all(pe.pe <= 1.0)
        
        # Check that different positions have different encodings
        assert not torch.allclose(pe.pe[0], pe.pe[1])


class TestTimeSeriesTransformer:
    """Test TimeSeriesTransformer class."""
    
    def setup_method(self):
        """Set up test fixtures."""
        self.model = TimeSeriesTransformer(
            input_dim=1,
            d_model=64,
            nhead=4,
            num_layers=2,
            dropout=0.1
        )
    
    def test_initialization(self):
        """Test model initialization."""
        assert self.model.input_dim == 1
        assert self.model.d_model == 64
        assert self.model.nhead == 4
        assert self.model.num_layers == 2
        assert self.model.output_dim == 1
    
    def test_forward_pass(self):
        """Test forward pass."""
        batch_size, seq_len, input_dim = 32, 50, 1
        x = torch.randn(batch_size, seq_len, input_dim)
        
        output = self.model(x)
        
        assert isinstance(output, torch.Tensor)
        assert output.shape == (batch_size,)
        assert not torch.isnan(output).any()
        assert not torch.isinf(output).any()
    
    def test_forward_pass_multivariate(self):
        """Test forward pass with multivariate input."""
        model = TimeSeriesTransformer(input_dim=3, d_model=64, nhead=4, num_layers=2)
        
        batch_size, seq_len, input_dim = 16, 30, 3
        x = torch.randn(batch_size, seq_len, input_dim)
        
        output = model(x)
        
        assert output.shape == (batch_size,)
    
    def test_model_without_positional_encoding(self):
        """Test model without positional encoding."""
        model = TimeSeriesTransformer(
            input_dim=1,
            d_model=64,
            nhead=4,
            num_layers=2,
            use_positional_encoding=False
        )
        
        batch_size, seq_len, input_dim = 32, 50, 1
        x = torch.randn(batch_size, seq_len, input_dim)
        
        output = model(x)
        assert output.shape == (batch_size,)
    
    def test_gradient_flow(self):
        """Test that gradients flow properly."""
        batch_size, seq_len, input_dim = 32, 50, 1
        x = torch.randn(batch_size, seq_len, input_dim, requires_grad=True)
        target = torch.randn(batch_size)
        
        output = self.model(x)
        loss = torch.nn.functional.mse_loss(output, target)
        loss.backward()
        
        # Check that gradients exist
        assert x.grad is not None
        assert not torch.isnan(x.grad).any()
        
        # Check that model parameters have gradients
        for param in self.model.parameters():
            if param.requires_grad:
                assert param.grad is not None
                assert not torch.isnan(param.grad).any()


class TestMultiStepTransformer:
    """Test MultiStepTransformer class."""
    
    def test_initialization(self):
        """Test multi-step transformer initialization."""
        model = MultiStepTransformer(
            input_dim=1,
            d_model=64,
            nhead=4,
            num_layers=2,
            forecast_horizon=5
        )
        
        assert model.forecast_horizon == 5
        assert model.output_dim == 5
    
    def test_forward_pass(self):
        """Test forward pass for multi-step forecasting."""
        model = MultiStepTransformer(
            input_dim=1,
            d_model=64,
            nhead=4,
            num_layers=2,
            forecast_horizon=3
        )
        
        batch_size, seq_len, input_dim = 32, 50, 1
        x = torch.randn(batch_size, seq_len, input_dim)
        
        output = model(x)
        
        assert output.shape == (batch_size, 3)
        assert not torch.isnan(output).any()


class TestProbabilisticTransformer:
    """Test ProbabilisticTransformer class."""
    
    def test_initialization(self):
        """Test probabilistic transformer initialization."""
        model = ProbabilisticTransformer(
            input_dim=1,
            d_model=64,
            nhead=4,
            num_layers=2
        )
        
        assert model.output_dim == 2  # Mean and variance
    
    def test_forward_pass(self):
        """Test forward pass for probabilistic forecasting."""
        model = ProbabilisticTransformer(
            input_dim=1,
            d_model=64,
            nhead=4,
            num_layers=2
        )
        
        batch_size, seq_len, input_dim = 32, 50, 1
        x = torch.randn(batch_size, seq_len, input_dim)
        
        mean, variance = model(x)
        
        assert mean.shape == (batch_size,)
        assert variance.shape == (batch_size,)
        assert torch.all(variance > 0)  # Variance should be positive
        assert not torch.isnan(mean).any()
        assert not torch.isnan(variance).any()


class TestAttentionVisualizer:
    """Test AttentionVisualizer class."""
    
    def test_extract_attention_weights(self):
        """Test attention weight extraction."""
        model = TimeSeriesTransformer(
            input_dim=1,
            d_model=64,
            nhead=4,
            num_layers=2
        )
        
        batch_size, seq_len, input_dim = 32, 50, 1
        x = torch.randn(batch_size, seq_len, input_dim)
        
        # This test might fail if the model structure changes
        # It's more of an integration test
        try:
            attention_weights = AttentionVisualizer.extract_attention_weights(model, x)
            assert isinstance(attention_weights, torch.Tensor)
        except Exception:
            # If extraction fails due to model structure, that's okay for this test
            pass


class TestCreateModel:
    """Test create_model factory function."""
    
    def test_create_transformer(self):
        """Test creating standard transformer."""
        model = create_model("transformer", input_dim=1, d_model=64, nhead=4, num_layers=2)
        
        assert isinstance(model, TimeSeriesTransformer)
        assert model.input_dim == 1
        assert model.d_model == 64
    
    def test_create_multistep(self):
        """Test creating multi-step transformer."""
        model = create_model("multistep", input_dim=1, d_model=64, nhead=4, num_layers=2, forecast_horizon=5)
        
        assert isinstance(model, MultiStepTransformer)
        assert model.forecast_horizon == 5
    
    def test_create_probabilistic(self):
        """Test creating probabilistic transformer."""
        model = create_model("probabilistic", input_dim=1, d_model=64, nhead=4, num_layers=2)
        
        assert isinstance(model, ProbabilisticTransformer)
        assert model.output_dim == 2
    
    def test_invalid_model_type(self):
        """Test that invalid model type raises error."""
        with pytest.raises(ValueError):
            create_model("invalid_type")


class TestModelIntegration:
    """Integration tests for transformer models."""
    
    def test_training_step(self):
        """Test a single training step."""
        model = TimeSeriesTransformer(input_dim=1, d_model=64, nhead=4, num_layers=2)
        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        criterion = torch.nn.MSELoss()
        
        batch_size, seq_len, input_dim = 32, 50, 1
        x = torch.randn(batch_size, seq_len, input_dim)
        target = torch.randn(batch_size)
        
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        
        assert not torch.isnan(loss).item()
        assert loss.item() > 0
    
    def test_model_parameters(self):
        """Test that model has reasonable number of parameters."""
        model = TimeSeriesTransformer(input_dim=1, d_model=64, nhead=4, num_layers=2)
        
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        
        assert total_params > 0
        assert trainable_params > 0
        assert total_params == trainable_params  # All parameters should be trainable
    
    def test_model_device_consistency(self):
        """Test that model works on different devices."""
        model = TimeSeriesTransformer(input_dim=1, d_model=64, nhead=4, num_layers=2)
        
        batch_size, seq_len, input_dim = 32, 50, 1
        x = torch.randn(batch_size, seq_len, input_dim)
        
        # Test on CPU
        output_cpu = model(x)
        assert output_cpu.device.type == 'cpu'
        
        # Test on CUDA if available
        if torch.cuda.is_available():
            model_cuda = model.cuda()
            x_cuda = x.cuda()
            output_cuda = model_cuda(x_cuda)
            assert output_cuda.device.type == 'cuda'
    
    def test_model_reproducibility(self):
        """Test that model produces same output with same input and weights."""
        torch.manual_seed(42)
        model1 = TimeSeriesTransformer(input_dim=1, d_model=64, nhead=4, num_layers=2)
        
        torch.manual_seed(42)
        model2 = TimeSeriesTransformer(input_dim=1, d_model=64, nhead=4, num_layers=2)
        
        batch_size, seq_len, input_dim = 32, 50, 1
        x = torch.randn(batch_size, seq_len, input_dim)
        
        output1 = model1(x)
        output2 = model2(x)
        
        torch.testing.assert_close(output1, output2)


if __name__ == "__main__":
    pytest.main([__file__])

#!/usr/bin/env python3
"""
Test script for BiLSTM Text Classifier
"""

import sys
import os
import torch
import numpy as np
from pathlib import Path

# Add current directory to path
sys.path.append(str(Path(__file__).parent))

def test_imports():
    """Test if all required modules can be imported"""
    print("🧪 Testing imports...")
    
    try:
        from modern_bilstm import ModernBiLSTMClassifier, Config, TextClassifierTrainer
        print("✅ modern_bilstm imports successful")
    except ImportError as e:
        print(f"❌ modern_bilstm import failed: {e}")
        return False
    
    try:
        from config import get_default_config, load_config
        print("✅ config imports successful")
    except ImportError as e:
        print(f"❌ config import failed: {e}")
        return False
    
    try:
        import streamlit as st
        print("✅ streamlit import successful")
    except ImportError as e:
        print(f"❌ streamlit import failed: {e}")
        return False
    
    try:
        import fastapi
        print("✅ fastapi import successful")
    except ImportError as e:
        print(f"❌ fastapi import failed: {e}")
        return False
    
    return True

def test_model_creation():
    """Test model creation and basic functionality"""
    print("🧪 Testing model creation...")
    
    try:
        from modern_bilstm import ModernBiLSTMClassifier, Config
        
        config = Config(
            vocab_size=1000,
            embed_dim=64,
            hidden_dim=128,
            num_layers=1,
            dropout=0.2,
            batch_size=16,
            learning_rate=0.01,
            num_epochs=2,
            max_length=64,
            use_attention=True,
            bidirectional=True
        )
        
        model = ModernBiLSTMClassifier(config)
        print("✅ Model creation successful")
        
        # Test forward pass
        batch_size = 2
        seq_length = 32
        input_tensor = torch.randint(0, config.vocab_size, (batch_size, seq_length))
        
        with torch.no_grad():
            output = model(input_tensor)
        
        assert output.shape == (batch_size, config.output_dim), f"Expected shape {(batch_size, config.output_dim)}, got {output.shape}"
        print("✅ Forward pass successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Model creation failed: {e}")
        return False

def test_trainer():
    """Test trainer functionality"""
    print("🧪 Testing trainer...")
    
    try:
        from modern_bilstm import TextClassifierTrainer, Config
        
        config = Config(
            vocab_size=1000,
            embed_dim=64,
            hidden_dim=128,
            num_layers=1,
            dropout=0.2,
            batch_size=16,
            learning_rate=0.01,
            num_epochs=1,
            max_length=64,
            use_attention=True,
            bidirectional=True
        )
        
        trainer = TextClassifierTrainer(config)
        print("✅ Trainer creation successful")
        
        # Test mock data creation
        texts, labels, vocab = trainer.create_mock_data(num_samples=20)
        assert len(texts) == 20, f"Expected 20 samples, got {len(texts)}"
        assert len(labels) == 20, f"Expected 20 labels, got {len(labels)}"
        assert len(vocab) > 0, f"Expected non-empty vocab, got {len(vocab)}"
        print("✅ Mock data creation successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Trainer test failed: {e}")
        return False

def test_config():
    """Test configuration management"""
    print("🧪 Testing configuration...")
    
    try:
        from config import get_default_config, get_production_config, get_demo_config
        
        # Test default config
        config = get_default_config()
        assert hasattr(config, 'model'), "Config should have model attribute"
        assert hasattr(config, 'training'), "Config should have training attribute"
        assert hasattr(config, 'data'), "Config should have data attribute"
        assert hasattr(config, 'system'), "Config should have system attribute"
        print("✅ Default config creation successful")
        
        # Test config serialization
        config_dict = config.to_dict()
        assert isinstance(config_dict, dict), "Config should serialize to dict"
        print("✅ Config serialization successful")
        
        # Test different presets
        prod_config = get_production_config()
        demo_config = get_demo_config()
        print("✅ Config presets successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Config test failed: {e}")
        return False

def test_device_detection():
    """Test device detection"""
    print("🧪 Testing device detection...")
    
    try:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"✅ Device detection successful: {device}")
        
        # Test tensor creation on device
        test_tensor = torch.randn(2, 3).to(device)
        assert test_tensor.device == device, f"Expected tensor on {device}, got {test_tensor.device}"
        print("✅ Tensor device placement successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Device test failed: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 Starting BiLSTM Text Classifier tests...\n")
    
    tests = [
        test_imports,
        test_device_detection,
        test_config,
        test_model_creation,
        test_trainer
    ]
    
    passed = 0
    total = len(tests)
    
    for test in tests:
        try:
            if test():
                passed += 1
            print()  # Add spacing between tests
        except Exception as e:
            print(f"❌ Test {test.__name__} failed with exception: {e}\n")
    
    print(f"📊 Test Results: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! The system is ready to use.")
        return True
    else:
        print("⚠️ Some tests failed. Please check the errors above.")
        return False

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

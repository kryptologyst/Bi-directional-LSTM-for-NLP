import json
import yaml
from dataclasses import dataclass, asdict
from typing import Dict, Any, Optional
import os
from pathlib import Path

@dataclass
class ModelConfig:
    """Model configuration parameters"""
    vocab_size: int = 10000
    embed_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.3
    output_dim: int = 2
    use_attention: bool = True
    bidirectional: bool = True
    max_length: int = 512

@dataclass
class TrainingConfig:
    """Training configuration parameters"""
    batch_size: int = 32
    learning_rate: float = 0.001
    num_epochs: int = 10
    weight_decay: float = 1e-5
    gradient_clip: float = 1.0
    early_stopping_patience: int = 5
    save_best_model: bool = True

@dataclass
class DataConfig:
    """Data configuration parameters"""
    train_split: float = 0.7
    val_split: float = 0.15
    test_split: float = 0.15
    num_samples: int = 2000
    min_length: int = 5
    max_length: int = 128
    shuffle_data: bool = True
    random_seed: int = 42

@dataclass
class SystemConfig:
    """System configuration parameters"""
    device: str = "auto"  # auto, cpu, cuda
    num_workers: int = 4
    pin_memory: bool = True
    mixed_precision: bool = False
    log_level: str = "INFO"
    save_dir: str = "./models"
    log_dir: str = "./logs"

@dataclass
class Config:
    """Main configuration class"""
    model: ModelConfig
    training: TrainingConfig
    data: DataConfig
    system: SystemConfig
    
    def __post_init__(self):
        """Post-initialization setup"""
        # Create directories if they don't exist
        Path(self.system.save_dir).mkdir(parents=True, exist_ok=True)
        Path(self.system.log_dir).mkdir(parents=True, exist_ok=True)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'Config':
        """Create Config from dictionary"""
        return cls(
            model=ModelConfig(**config_dict.get('model', {})),
            training=TrainingConfig(**config_dict.get('training', {})),
            data=DataConfig(**config_dict.get('data', {})),
            system=SystemConfig(**config_dict.get('system', {}))
        )
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert Config to dictionary"""
        return {
            'model': asdict(self.model),
            'training': asdict(self.training),
            'data': asdict(self.data),
            'system': asdict(self.system)
        }
    
    def save_json(self, filepath: str):
        """Save configuration to JSON file"""
        with open(filepath, 'w') as f:
            json.dump(self.to_dict(), f, indent=2)
    
    def save_yaml(self, filepath: str):
        """Save configuration to YAML file"""
        with open(filepath, 'w') as f:
            yaml.dump(self.to_dict(), f, default_flow_style=False)
    
    @classmethod
    def load_json(cls, filepath: str) -> 'Config':
        """Load configuration from JSON file"""
        with open(filepath, 'r') as f:
            config_dict = json.load(f)
        return cls.from_dict(config_dict)
    
    @classmethod
    def load_yaml(cls, filepath: str) -> 'Config':
        """Load configuration from YAML file"""
        with open(filepath, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)
    
    def update(self, **kwargs):
        """Update configuration parameters"""
        for key, value in kwargs.items():
            if hasattr(self, key):
                setattr(self, key, value)
            else:
                # Try to update nested configs
                for config_name in ['model', 'training', 'data', 'system']:
                    if hasattr(getattr(self, config_name), key):
                        setattr(getattr(self, config_name), key, value)
                        break

def get_default_config() -> Config:
    """Get default configuration"""
    return Config(
        model=ModelConfig(),
        training=TrainingConfig(),
        data=DataConfig(),
        system=SystemConfig()
    )

def get_production_config() -> Config:
    """Get production-optimized configuration"""
    return Config(
        model=ModelConfig(
            vocab_size=50000,
            embed_dim=256,
            hidden_dim=512,
            num_layers=3,
            dropout=0.4,
            max_length=256
        ),
        training=TrainingConfig(
            batch_size=64,
            learning_rate=0.0005,
            num_epochs=20,
            weight_decay=1e-4,
            early_stopping_patience=10
        ),
        data=DataConfig(
            num_samples=10000,
            max_length=256
        ),
        system=SystemConfig(
            device="cuda",
            num_workers=8,
            mixed_precision=True
        )
    )

def get_demo_config() -> Config:
    """Get demo configuration for quick testing"""
    return Config(
        model=ModelConfig(
            vocab_size=5000,
            embed_dim=64,
            hidden_dim=128,
            num_layers=1,
            dropout=0.2,
            max_length=64
        ),
        training=TrainingConfig(
            batch_size=16,
            learning_rate=0.01,
            num_epochs=5,
            early_stopping_patience=3
        ),
        data=DataConfig(
            num_samples=500,
            max_length=64
        ),
        system=SystemConfig(
            device="cpu",
            num_workers=2
        )
    )

# Configuration presets
CONFIG_PRESETS = {
    "default": get_default_config,
    "production": get_production_config,
    "demo": get_demo_config
}

def load_config(preset: str = "default", filepath: Optional[str] = None) -> Config:
    """Load configuration from preset or file"""
    if filepath:
        if filepath.endswith('.json'):
            return Config.load_json(filepath)
        elif filepath.endswith('.yaml') or filepath.endswith('.yml'):
            return Config.load_yaml(filepath)
        else:
            raise ValueError("Unsupported file format. Use .json or .yaml")
    
    if preset in CONFIG_PRESETS:
        return CONFIG_PRESETS[preset]()
    else:
        raise ValueError(f"Unknown preset: {preset}. Available presets: {list(CONFIG_PRESETS.keys())}")

if __name__ == "__main__":
    # Example usage
    config = get_default_config()
    
    # Save configurations
    config.save_json("config.json")
    config.save_yaml("config.yaml")
    
    # Load configurations
    config_from_json = Config.load_json("config.json")
    config_from_yaml = Config.load_yaml("config.yaml")
    
    print("Default config:")
    print(json.dumps(config.to_dict(), indent=2))
    
    print("\nProduction config:")
    prod_config = get_production_config()
    print(json.dumps(prod_config.to_dict(), indent=2))

# Project 130: Modern Bi-directional LSTM for NLP
# Enhanced implementation with latest PyTorch, attention mechanisms, and comprehensive evaluation

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.nn.utils.rnn import pad_sequence
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import seaborn as sns
from tqdm import tqdm
import json
import os
from typing import Dict, List, Tuple, Optional
import logging
from dataclasses import dataclass
import random

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)
random.seed(42)

@dataclass
class Config:
    """Configuration class for model hyperparameters"""
    vocab_size: int = 10000
    embed_dim: int = 128
    hidden_dim: int = 256
    num_layers: int = 2
    dropout: float = 0.3
    output_dim: int = 2
    batch_size: int = 32
    learning_rate: float = 0.001
    num_epochs: int = 10
    max_length: int = 512
    use_attention: bool = True
    bidirectional: bool = True

class MockTextDataset(Dataset):
    """Mock dataset for text classification with sentiment labels"""
    
    def __init__(self, texts: List[str], labels: List[int], vocab: Dict[str, int], max_length: int = 512):
        self.texts = texts
        self.labels = labels
        self.vocab = vocab
        self.max_length = max_length
        
    def __len__(self):
        return len(self.texts)
    
    def __getitem__(self, idx):
        text = self.texts[idx]
        label = self.labels[idx]
        
        # Simple tokenization (split by spaces)
        tokens = text.lower().split()[:self.max_length]
        token_ids = [self.vocab.get(token, self.vocab['<unk>']) for token in tokens]
        
        # Pad or truncate
        if len(token_ids) < self.max_length:
            token_ids.extend([self.vocab['<pad>']] * (self.max_length - len(token_ids)))
        else:
            token_ids = token_ids[:self.max_length]
            
        return torch.tensor(token_ids, dtype=torch.long), torch.tensor(label, dtype=torch.long)

class AttentionLayer(nn.Module):
    """Attention mechanism for BiLSTM"""
    
    def __init__(self, hidden_dim: int):
        super(AttentionLayer, self).__init__()
        self.attention = nn.Linear(hidden_dim * 2, 1)  # *2 for bidirectional
        
    def forward(self, lstm_output):
        # lstm_output: (batch_size, seq_len, hidden_dim * 2)
        attention_weights = torch.softmax(self.attention(lstm_output), dim=1)
        # Weighted sum
        context_vector = torch.sum(attention_weights * lstm_output, dim=1)
        return context_vector, attention_weights

class ModernBiLSTMClassifier(nn.Module):
    """Enhanced BiLSTM with attention mechanism and modern architecture"""
    
    def __init__(self, config: Config):
        super(ModernBiLSTMClassifier, self).__init__()
        self.config = config
        
        # Embedding layer
        self.embedding = nn.Embedding(
            config.vocab_size, 
            config.embed_dim, 
            padding_idx=0
        )
        
        # BiLSTM layers
        self.lstm = nn.LSTM(
            config.embed_dim,
            config.hidden_dim,
            num_layers=config.num_layers,
            batch_first=True,
            bidirectional=config.bidirectional,
            dropout=config.dropout if config.num_layers > 1 else 0
        )
        
        # Attention mechanism
        if config.use_attention:
            self.attention = AttentionLayer(config.hidden_dim)
        
        # Output layers
        lstm_output_dim = config.hidden_dim * 2 if config.bidirectional else config.hidden_dim
        self.dropout = nn.Dropout(config.dropout)
        self.fc1 = nn.Linear(lstm_output_dim, lstm_output_dim // 2)
        self.fc2 = nn.Linear(lstm_output_dim // 2, config.output_dim)
        self.relu = nn.ReLU()
        
    def forward(self, x):
        # Embedding
        embedded = self.embedding(x)  # (batch_size, seq_len, embed_dim)
        
        # LSTM
        lstm_out, (hidden, cell) = self.lstm(embedded)  # (batch_size, seq_len, hidden_dim * 2)
        
        if self.config.use_attention:
            # Attention mechanism
            context_vector, attention_weights = self.attention(lstm_out)
            output = context_vector
        else:
            # Mean pooling
            output = torch.mean(lstm_out, dim=1)
        
        # Fully connected layers
        output = self.dropout(output)
        output = self.relu(self.fc1(output))
        output = self.dropout(output)
        output = self.fc2(output)
        
        return output

class TextClassifierTrainer:
    """Trainer class for the BiLSTM text classifier"""
    
    def __init__(self, config: Config):
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        logger.info(f"Using device: {self.device}")
        
        # Initialize model
        self.model = ModernBiLSTMClassifier(config).to(self.device)
        self.criterion = nn.CrossEntropyLoss()
        self.optimizer = optim.Adam(self.model.parameters(), lr=config.learning_rate)
        
        # Training history
        self.train_losses = []
        self.val_losses = []
        self.train_accuracies = []
        self.val_accuracies = []
        
    def create_mock_data(self, num_samples: int = 1000) -> Tuple[List[str], List[int], Dict[str, int]]:
        """Create mock sentiment analysis dataset"""
        
        # Sample positive and negative texts
        positive_texts = [
            "This movie is absolutely fantastic and amazing!",
            "I love this product, it works perfectly.",
            "Great service, highly recommended!",
            "Excellent quality and fast delivery.",
            "Outstanding performance, best I've ever seen.",
            "Wonderful experience, will definitely buy again.",
            "Perfect solution for my needs.",
            "Amazing results, exceeded my expectations.",
            "Fantastic customer support, very helpful.",
            "Brilliant design and functionality."
        ]
        
        negative_texts = [
            "This is terrible, worst purchase ever.",
            "Poor quality, complete waste of money.",
            "Awful service, would not recommend.",
            "Disappointed with this product.",
            "Bad experience, very slow delivery.",
            "Not worth the price, very cheap quality.",
            "Horrible customer service.",
            "Defective product, doesn't work properly.",
            "Waste of time and money.",
            "Very disappointed, expected much better."
        ]
        
        # Generate more samples by combining and modifying
        texts = []
        labels = []
        
        for _ in range(num_samples // 2):
            # Positive samples
            base_text = random.choice(positive_texts)
            # Add some variation
            variations = ["", "Really ", "Absolutely ", "Definitely ", "Totally "]
            prefix = random.choice(variations)
            texts.append(prefix + base_text)
            labels.append(1)
            
            # Negative samples
            base_text = random.choice(negative_texts)
            variations = ["", "Really ", "Absolutely ", "Definitely ", "Totally "]
            prefix = random.choice(variations)
            texts.append(prefix + base_text)
            labels.append(0)
        
        # Create vocabulary
        all_tokens = set()
        for text in texts:
            tokens = text.lower().split()
            all_tokens.update(tokens)
        
        vocab = {'<pad>': 0, '<unk>': 1}
        for i, token in enumerate(sorted(all_tokens), 2):
            vocab[token] = i
            
        logger.info(f"Created mock dataset with {len(texts)} samples and {len(vocab)} vocabulary size")
        return texts, labels, vocab
    
    def train_epoch(self, train_loader: DataLoader) -> Tuple[float, float]:
        """Train for one epoch"""
        self.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(tqdm(train_loader, desc="Training")):
            data, target = data.to(self.device), target.to(self.device)
            
            self.optimizer.zero_grad()
            output = self.model(data)
            loss = self.criterion(output, target)
            loss.backward()
            self.optimizer.step()
            
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100. * correct / total
        return avg_loss, accuracy
    
    def validate(self, val_loader: DataLoader) -> Tuple[float, float]:
        """Validate the model"""
        self.model.eval()
        total_loss = 0
        correct = 0
        total = 0
        
        with torch.no_grad():
            for data, target in tqdm(val_loader, desc="Validating"):
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                loss = self.criterion(output, target)
                
                total_loss += loss.item()
                pred = output.argmax(dim=1)
                correct += pred.eq(target).sum().item()
                total += target.size(0)
        
        avg_loss = total_loss / len(val_loader)
        accuracy = 100. * correct / total
        return avg_loss, accuracy
    
    def train(self, train_loader: DataLoader, val_loader: DataLoader):
        """Full training loop"""
        logger.info("Starting training...")
        
        for epoch in range(self.config.num_epochs):
            # Train
            train_loss, train_acc = self.train_epoch(train_loader)
            
            # Validate
            val_loss, val_acc = self.validate(val_loader)
            
            # Store metrics
            self.train_losses.append(train_loss)
            self.val_losses.append(val_loss)
            self.train_accuracies.append(train_acc)
            self.val_accuracies.append(val_acc)
            
            logger.info(f"Epoch {epoch+1}/{self.config.num_epochs}: "
                       f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.2f}%, "
                       f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.2f}%")
    
    def evaluate(self, test_loader: DataLoader) -> Dict:
        """Comprehensive evaluation"""
        self.model.eval()
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for data, target in test_loader:
                data, target = data.to(self.device), target.to(self.device)
                output = self.model(data)
                pred = output.argmax(dim=1)
                
                all_predictions.extend(pred.cpu().numpy())
                all_targets.extend(target.cpu().numpy())
        
        # Calculate metrics
        accuracy = accuracy_score(all_targets, all_predictions)
        report = classification_report(all_targets, all_predictions, output_dict=True)
        cm = confusion_matrix(all_targets, all_predictions)
        
        return {
            'accuracy': accuracy,
            'classification_report': report,
            'confusion_matrix': cm,
            'predictions': all_predictions,
            'targets': all_targets
        }
    
    def plot_training_history(self):
        """Plot training history"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        # Loss plot
        ax1.plot(self.train_losses, label='Train Loss')
        ax1.plot(self.val_losses, label='Validation Loss')
        ax1.set_title('Training and Validation Loss')
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.legend()
        ax1.grid(True)
        
        # Accuracy plot
        ax2.plot(self.train_accuracies, label='Train Accuracy')
        ax2.plot(self.val_accuracies, label='Validation Accuracy')
        ax2.set_title('Training and Validation Accuracy')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy (%)')
        ax2.legend()
        ax2.grid(True)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def plot_confusion_matrix(self, cm: np.ndarray):
        """Plot confusion matrix"""
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Negative', 'Positive'],
                   yticklabels=['Negative', 'Positive'])
        plt.title('Confusion Matrix')
        plt.ylabel('True Label')
        plt.xlabel('Predicted Label')
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def save_model(self, path: str):
        """Save the trained model"""
        torch.save({
            'model_state_dict': self.model.state_dict(),
            'config': self.config,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
            'train_accuracies': self.train_accuracies,
            'val_accuracies': self.val_accuracies
        }, path)
        logger.info(f"Model saved to {path}")
    
    def load_model(self, path: str):
        """Load a trained model"""
        checkpoint = torch.load(path, map_location=self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        self.train_accuracies = checkpoint.get('train_accuracies', [])
        self.val_accuracies = checkpoint.get('val_accuracies', [])
        logger.info(f"Model loaded from {path}")

def main():
    """Main function to run the training pipeline"""
    
    # Configuration
    config = Config(
        vocab_size=10000,
        embed_dim=128,
        hidden_dim=256,
        num_layers=2,
        dropout=0.3,
        batch_size=32,
        learning_rate=0.001,
        num_epochs=10,
        max_length=128,
        use_attention=True,
        bidirectional=True
    )
    
    # Initialize trainer
    trainer = TextClassifierTrainer(config)
    
    # Create mock data
    texts, labels, vocab = trainer.create_mock_data(num_samples=2000)
    
    # Update vocab size in config
    config.vocab_size = len(vocab)
    
    # Create datasets
    train_texts, test_texts, train_labels, test_labels = train_test_split(
        texts, labels, test_size=0.2, random_state=42, stratify=labels
    )
    
    train_texts, val_texts, train_labels, val_labels = train_test_split(
        train_texts, train_labels, test_size=0.2, random_state=42, stratify=train_labels
    )
    
    # Create data loaders
    train_dataset = MockTextDataset(train_texts, train_labels, vocab, config.max_length)
    val_dataset = MockTextDataset(val_texts, val_labels, vocab, config.max_length)
    test_dataset = MockTextDataset(test_texts, test_labels, vocab, config.max_length)
    
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=config.batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)
    
    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Validation samples: {len(val_dataset)}")
    logger.info(f"Test samples: {len(test_dataset)}")
    
    # Train the model
    trainer.train(train_loader, val_loader)
    
    # Evaluate
    results = trainer.evaluate(test_loader)
    logger.info(f"Test Accuracy: {results['accuracy']:.4f}")
    logger.info(f"Classification Report:\n{classification_report(results['targets'], results['predictions'])}")
    
    # Plot results
    trainer.plot_training_history()
    trainer.plot_confusion_matrix(results['confusion_matrix'])
    
    # Save model
    trainer.save_model('bilstm_model.pth')
    
    logger.info("Training completed successfully!")

if __name__ == "__main__":
    main()

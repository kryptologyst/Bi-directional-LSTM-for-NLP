#!/usr/bin/env python3
"""
Demo script for BiLSTM Text Classifier
"""

import torch
import numpy as np
from modern_bilstm import TextClassifierTrainer, Config
import matplotlib.pyplot as plt
import time

def run_demo():
    """Run a complete demo of the BiLSTM system"""
    
    print("🎬 BiLSTM Text Classifier Demo")
    print("=" * 50)
    
    # Configuration for demo
    config = Config(
        vocab_size=5000,
        embed_dim=64,
        hidden_dim=128,
        num_layers=1,
        dropout=0.2,
        batch_size=16,
        learning_rate=0.01,
        num_epochs=3,
        max_length=64,
        use_attention=True,
        bidirectional=True
    )
    
    print(f"📋 Configuration:")
    print(f"   - Embedding Dimension: {config.embed_dim}")
    print(f"   - Hidden Dimension: {config.hidden_dim}")
    print(f"   - Layers: {config.num_layers}")
    print(f"   - Attention: {config.use_attention}")
    print(f"   - Bidirectional: {config.bidirectional}")
    print(f"   - Device: {torch.device('cuda' if torch.cuda.is_available() else 'cpu')}")
    print()
    
    # Initialize trainer
    print("🚀 Initializing trainer...")
    trainer = TextClassifierTrainer(config)
    
    # Create mock data
    print("📊 Creating mock dataset...")
    texts, labels, vocab = trainer.create_mock_data(num_samples=200)
    config.vocab_size = len(vocab)
    
    print(f"   - Dataset size: {len(texts)} samples")
    print(f"   - Vocabulary size: {len(vocab)}")
    print(f"   - Positive samples: {sum(labels)}")
    print(f"   - Negative samples: {len(labels) - sum(labels)}")
    print()
    
    # Reinitialize model with correct vocab size
    trainer.model = trainer.model.__class__(config).to(trainer.device)
    
    # Show sample data
    print("📝 Sample data:")
    for i in range(3):
        sentiment = "Positive" if labels[i] == 1 else "Negative"
        print(f"   {i+1}. [{sentiment}] {texts[i]}")
    print()
    
    # Quick training demo
    print("🏋️ Training model (demo with 3 epochs)...")
    start_time = time.time()
    
    # Create simple data loaders for demo
    from torch.utils.data import DataLoader, Dataset
    
    class SimpleDataset(Dataset):
        def __init__(self, texts, labels, vocab, max_length):
            self.texts = texts
            self.labels = labels
            self.vocab = vocab
            self.max_length = max_length
        
        def __len__(self):
            return len(self.texts)
        
        def __getitem__(self, idx):
            text = self.texts[idx]
            label = self.labels[idx]
            
            tokens = text.lower().split()[:self.max_length]
            token_ids = [self.vocab.get(token, self.vocab['<unk>']) for token in tokens]
            
            if len(token_ids) < self.max_length:
                token_ids.extend([self.vocab['<pad>']] * (self.max_length - len(token_ids)))
            else:
                token_ids = token_ids[:self.max_length]
            
            return torch.tensor(token_ids, dtype=torch.long), torch.tensor(label, dtype=torch.long)
    
    # Split data
    train_size = int(0.8 * len(texts))
    train_texts, train_labels = texts[:train_size], labels[:train_size]
    test_texts, test_labels = texts[train_size:], labels[train_size:]
    
    train_dataset = SimpleDataset(train_texts, train_labels, vocab, config.max_length)
    test_dataset = SimpleDataset(test_texts, test_labels, vocab, config.max_length)
    
    train_loader = DataLoader(train_dataset, batch_size=config.batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=config.batch_size, shuffle=False)
    
    # Training loop
    trainer.train_losses = []
    trainer.val_losses = []
    trainer.train_accuracies = []
    trainer.val_accuracies = []
    
    for epoch in range(config.num_epochs):
        # Train
        trainer.model.train()
        total_loss = 0
        correct = 0
        total = 0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(trainer.device), target.to(trainer.device)
            
            trainer.optimizer.zero_grad()
            output = trainer.model(data)
            loss = trainer.criterion(output, target)
            loss.backward()
            trainer.optimizer.step()
            
            total_loss += loss.item()
            pred = output.argmax(dim=1)
            correct += pred.eq(target).sum().item()
            total += target.size(0)
        
        avg_loss = total_loss / len(train_loader)
        accuracy = 100. * correct / total
        
        trainer.train_losses.append(avg_loss)
        trainer.train_accuracies.append(accuracy)
        
        print(f"   Epoch {epoch+1}/{config.num_epochs}: Loss = {avg_loss:.4f}, Accuracy = {accuracy:.2f}%")
    
    training_time = time.time() - start_time
    print(f"✅ Training completed in {training_time:.2f} seconds")
    print()
    
    # Test the model
    print("🧪 Testing model...")
    trainer.model.eval()
    test_correct = 0
    test_total = 0
    
    with torch.no_grad():
        for data, target in test_loader:
            data, target = data.to(trainer.device), target.to(trainer.device)
            output = trainer.model(data)
            pred = output.argmax(dim=1)
            test_correct += pred.eq(target).sum().item()
            test_total += target.size(0)
    
    test_accuracy = 100. * test_correct / test_total
    print(f"✅ Test Accuracy: {test_accuracy:.2f}%")
    print()
    
    # Demo predictions
    print("🔮 Demo predictions:")
    demo_texts = [
        "This movie is absolutely fantastic!",
        "Terrible product, waste of money.",
        "Great service, highly recommended!",
        "Poor quality, very disappointed."
    ]
    
    def predict_text(text):
        tokens = text.lower().split()[:config.max_length]
        token_ids = [vocab.get(token, vocab['<unk>']) for token in tokens]
        
        if len(token_ids) < config.max_length:
            token_ids.extend([vocab['<pad>']] * (config.max_length - len(token_ids)))
        else:
            token_ids = token_ids[:config.max_length]
        
        input_tensor = torch.tensor([token_ids], dtype=torch.long).to(trainer.device)
        
        with torch.no_grad():
            output = trainer.model(input_tensor)
            probabilities = torch.softmax(output, dim=1)
            prediction = output.argmax(dim=1).item()
            confidence = probabilities[0][prediction].item()
        
        sentiment = "Positive" if prediction == 1 else "Negative"
        return sentiment, confidence
    
    for text in demo_texts:
        sentiment, confidence = predict_text(text)
        print(f"   '{text}'")
        print(f"   → {sentiment} (confidence: {confidence:.2%})")
        print()
    
    # Show training progress
    if len(trainer.train_losses) > 1:
        print("📈 Training progress:")
        print(f"   Initial Loss: {trainer.train_losses[0]:.4f}")
        print(f"   Final Loss: {trainer.train_losses[-1]:.4f}")
        print(f"   Loss Reduction: {((trainer.train_losses[0] - trainer.train_losses[-1]) / trainer.train_losses[0] * 100):.1f}%")
        print()
    
    print("🎉 Demo completed successfully!")
    print("\nNext steps:")
    print("1. Run 'streamlit run app.py' for the web interface")
    print("2. Run 'python api.py' for the REST API")
    print("3. Check README.md for detailed usage instructions")

if __name__ == "__main__":
    run_demo()

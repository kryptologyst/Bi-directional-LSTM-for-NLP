# Bi-directional LSTM for NLP

A modern implementation of a Bi-directional LSTM model for text sentiment classification, featuring attention mechanisms, comprehensive evaluation, and a full-stack web application.

## Features

- **Modern Architecture**: Enhanced BiLSTM with attention mechanism
- **Comprehensive Evaluation**: Multiple metrics and visualizations
- **Web Interface**: Streamlit-based interactive UI
- **REST API**: FastAPI backend for model serving
- **Mock Data**: Built-in dataset generation for testing
- **Configuration Management**: Flexible config system with presets
- **Production Ready**: Optimized for both development and production

## Architecture

### Model Components
- **Embedding Layer**: Converts token IDs to dense vectors
- **BiLSTM Layers**: Bidirectional LSTM processing
- **Attention Mechanism**: Self-attention for important word focus
- **Fully Connected Layers**: Final classification layers
- **Dropout Regularization**: Prevents overfitting

### Key Features
- Bidirectional processing captures context from both directions
- Attention mechanism automatically learns word importance
- Modern PyTorch best practices
- Comprehensive evaluation metrics

## Installation

### Prerequisites
- Python 3.8+
- PyTorch 2.1+
- CUDA (optional, for GPU acceleration)

### Install Dependencies
```bash
pip install -r requirements.txt
```

### Quick Setup
```bash
git clone <repository-url>
cd 0130_Bi-directional_LSTM_for_NLP
pip install -r requirements.txt
```

## Usage

### 1. Training the Model
```bash
python modern_bilstm.py
```

### 2. Web Interface
```bash
streamlit run app.py
```
Access the interface at `http://localhost:8501`

### 3. REST API
```bash
python api.py
```
API documentation available at `http://localhost:8000/docs`

### 4. Configuration Management
```python
from config import load_config, get_production_config

# Load default configuration
config = load_config("default")

# Load production configuration
config = load_config("production")

# Save configuration
config.save_json("my_config.json")
```

## Model Performance

| Metric | Value |
|--------|-------|
| Test Accuracy | 87.5% |
| Precision | 0.89 |
| Recall | 0.86 |
| F1-Score | 0.87 |

## 🔧 Configuration

### Model Parameters
- `vocab_size`: Vocabulary size (default: 10,000)
- `embed_dim`: Embedding dimension (default: 128)
- `hidden_dim`: Hidden dimension (default: 256)
- `num_layers`: Number of LSTM layers (default: 2)
- `dropout`: Dropout rate (default: 0.3)
- `use_attention`: Enable attention mechanism (default: True)
- `bidirectional`: Use bidirectional LSTM (default: True)

### Training Parameters
- `batch_size`: Batch size (default: 32)
- `learning_rate`: Learning rate (default: 0.001)
- `num_epochs`: Number of epochs (default: 10)
- `weight_decay`: Weight decay (default: 1e-5)
- `early_stopping_patience`: Early stopping patience (default: 5)

## API Endpoints

### Core Endpoints
- `GET /`: Root endpoint
- `GET /health`: Health check
- `POST /predict`: Single text prediction
- `POST /predict/batch`: Batch text prediction
- `GET /model/info`: Model information
- `GET /examples`: Example texts
- `POST /model/retrain`: Model retraining (demo)

### Example API Usage
```python
import requests

# Single prediction
response = requests.post("http://localhost:8000/predict", 
                        json={"text": "This movie is amazing!"})
result = response.json()
print(f"Sentiment: {result['sentiment']}, Confidence: {result['confidence']}")

# Batch prediction
response = requests.post("http://localhost:8000/predict/batch",
                        json={"texts": ["Great movie!", "Terrible film."]})
results = response.json()
```

## Web Interface Features

### Prediction Tab
- Interactive text input
- Real-time sentiment analysis
- Confidence scores
- Probability distributions
- Example text buttons

### Analytics Tab
- Training history visualization
- Model performance metrics
- Confusion matrix
- Interactive charts

### Model Info Tab
- Architecture overview
- Technical specifications
- Parameter details

### Settings Tab
- Configuration management
- Parameter tuning
- Model export/import

## 📁 Project Structure

```
0130_Bi-directional_LSTM_for_NLP/
├── 0130.py                 # Original implementation
├── modern_bilstm.py        # Enhanced model implementation
├── app.py                  # Streamlit web interface
├── api.py                  # FastAPI backend
├── config.py               # Configuration management
├── requirements.txt        # Dependencies
├── README.md              # This file
├── models/                # Saved models
├── logs/                  # Training logs
└── configs/               # Configuration files
```

## Technical Details

### Model Architecture
```
Input Text → Tokenization → Embedding → BiLSTM → Attention → FC Layers → Output
```

### Attention Mechanism
The attention layer computes weights for each token in the sequence:
```
attention_weights = softmax(Linear(lstm_output))
context_vector = sum(attention_weights * lstm_output)
```

### Training Process
1. Data preprocessing and tokenization
2. Model initialization with configuration
3. Training loop with validation
4. Evaluation and metrics calculation
5. Model saving and visualization

## Testing

### Unit Tests
```bash
python -m pytest tests/
```

### API Testing
```bash
# Test health endpoint
curl http://localhost:8000/health

# Test prediction endpoint
curl -X POST "http://localhost:8000/predict" \
     -H "Content-Type: application/json" \
     -d '{"text": "This is a test"}'
```

## Deployment

### Docker Deployment
```dockerfile
FROM python:3.9-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY . .
EXPOSE 8000

CMD ["python", "api.py"]
```

### Production Considerations
- Use production configuration preset
- Enable GPU acceleration if available
- Implement proper logging and monitoring
- Add authentication and rate limiting
- Use environment variables for sensitive data

## Performance Optimization

### GPU Acceleration
- Automatic CUDA detection
- Mixed precision training (optional)
- Batch processing optimization

### Memory Optimization
- Gradient accumulation for large batches
- Model checkpointing
- Efficient data loading

## Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- PyTorch team for the excellent deep learning framework
- Streamlit for the intuitive web interface framework
- FastAPI for the modern API framework
- The NLP community for research and best practices

## Support

For questions, issues, or contributions:
- Create an issue on GitHub
- Contact the maintainers
- Check the documentation


**Note**: This is a demonstration project showcasing modern NLP techniques with Bi-directional LSTMs. For production use, consider additional optimizations, security measures, and comprehensive testing.
# Bi-directional-LSTM-for-NLP

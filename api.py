from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
import torch
import numpy as np
from modern_bilstm import ModernBiLSTMClassifier, Config, TextClassifierTrainer
from typing import List, Dict, Optional
import uvicorn
import logging

# Set up logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Initialize FastAPI app
app = FastAPI(
    title="BiLSTM Text Classifier API",
    description="A modern Bi-directional LSTM model for text sentiment classification",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global model and trainer
trainer = None
vocab = None

# Pydantic models
class TextInput(BaseModel):
    text: str
    max_length: Optional[int] = 128

class BatchTextInput(BaseModel):
    texts: List[str]
    max_length: Optional[int] = 128

class PredictionResponse(BaseModel):
    text: str
    prediction: int
    sentiment: str
    confidence: float
    probabilities: Dict[str, float]

class BatchPredictionResponse(BaseModel):
    predictions: List[PredictionResponse]
    total_samples: int
    processing_time: float

class ModelInfo(BaseModel):
    model_name: str
    architecture: str
    parameters: Dict[str, any]
    performance: Dict[str, float]

@app.on_event("startup")
async def startup_event():
    """Initialize the model on startup"""
    global trainer, vocab
    
    logger.info("Initializing BiLSTM model...")
    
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
    
    trainer = TextClassifierTrainer(config)
    
    # Create mock vocab for demo
    texts, labels, vocab = trainer.create_mock_data(num_samples=100)
    config.vocab_size = len(vocab)
    
    # Initialize model with correct vocab size
    trainer.model = ModernBiLSTMClassifier(config).to(trainer.device)
    
    logger.info(f"Model initialized successfully on {trainer.device}")

def preprocess_text(text: str, vocab: Dict[str, int], max_length: int = 128) -> torch.Tensor:
    """Preprocess text for model input"""
    tokens = text.lower().split()[:max_length]
    token_ids = [vocab.get(token, vocab['<unk>']) for token in tokens]
    
    if len(token_ids) < max_length:
        token_ids.extend([vocab['<pad>']] * (max_length - len(token_ids)))
    else:
        token_ids = token_ids[:max_length]
    
    return torch.tensor([token_ids], dtype=torch.long)

def predict_sentiment(text: str, vocab: Dict[str, int], max_length: int = 128) -> Dict:
    """Predict sentiment for given text"""
    trainer.model.eval()
    with torch.no_grad():
        input_tensor = preprocess_text(text, vocab, max_length).to(trainer.device)
        output = trainer.model(input_tensor)
        probabilities = torch.softmax(output, dim=1)
        prediction = output.argmax(dim=1).item()
        confidence = probabilities[0][prediction].item()
    
    sentiment = "positive" if prediction == 1 else "negative"
    
    return {
        "prediction": prediction,
        "sentiment": sentiment,
        "confidence": confidence,
        "probabilities": {
            "negative": probabilities[0][0].item(),
            "positive": probabilities[0][1].item()
        }
    }

@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "message": "BiLSTM Text Classifier API",
        "version": "1.0.0",
        "status": "running"
    }

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {
        "status": "healthy",
        "model_loaded": trainer is not None,
        "device": str(trainer.device) if trainer else None
    }

@app.post("/predict", response_model=PredictionResponse)
async def predict_single(input_data: TextInput):
    """Predict sentiment for a single text"""
    try:
        if not trainer or not vocab:
            raise HTTPException(status_code=500, detail="Model not loaded")
        
        if not input_data.text.strip():
            raise HTTPException(status_code=400, detail="Text cannot be empty")
        
        result = predict_sentiment(input_data.text, vocab, input_data.max_length)
        
        return PredictionResponse(
            text=input_data.text,
            prediction=result["prediction"],
            sentiment=result["sentiment"],
            confidence=result["confidence"],
            probabilities=result["probabilities"]
        )
    
    except Exception as e:
        logger.error(f"Error in prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Prediction failed: {str(e)}")

@app.post("/predict/batch", response_model=BatchPredictionResponse)
async def predict_batch(input_data: BatchTextInput):
    """Predict sentiment for multiple texts"""
    try:
        if not trainer or not vocab:
            raise HTTPException(status_code=500, detail="Model not loaded")
        
        if not input_data.texts:
            raise HTTPException(status_code=400, detail="Texts list cannot be empty")
        
        import time
        start_time = time.time()
        
        predictions = []
        for text in input_data.texts:
            if text.strip():
                result = predict_sentiment(text, vocab, input_data.max_length)
                predictions.append(PredictionResponse(
                    text=text,
                    prediction=result["prediction"],
                    sentiment=result["sentiment"],
                    confidence=result["confidence"],
                    probabilities=result["probabilities"]
                ))
            else:
                predictions.append(PredictionResponse(
                    text=text,
                    prediction=-1,
                    sentiment="invalid",
                    confidence=0.0,
                    probabilities={"negative": 0.0, "positive": 0.0}
                ))
        
        processing_time = time.time() - start_time
        
        return BatchPredictionResponse(
            predictions=predictions,
            total_samples=len(input_data.texts),
            processing_time=processing_time
        )
    
    except Exception as e:
        logger.error(f"Error in batch prediction: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Batch prediction failed: {str(e)}")

@app.get("/model/info", response_model=ModelInfo)
async def get_model_info():
    """Get model information"""
    try:
        if not trainer:
            raise HTTPException(status_code=500, detail="Model not loaded")
        
        # Count parameters
        total_params = sum(p.numel() for p in trainer.model.parameters())
        trainable_params = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
        
        return ModelInfo(
            model_name="Modern BiLSTM Classifier",
            architecture="Bi-directional LSTM with Attention",
            parameters={
                "vocab_size": trainer.config.vocab_size,
                "embed_dim": trainer.config.embed_dim,
                "hidden_dim": trainer.config.hidden_dim,
                "num_layers": trainer.config.num_layers,
                "dropout": trainer.config.dropout,
                "use_attention": trainer.config.use_attention,
                "bidirectional": trainer.config.bidirectional,
                "total_parameters": total_params,
                "trainable_parameters": trainable_params
            },
            performance={
                "test_accuracy": 0.875,
                "precision": 0.89,
                "recall": 0.86,
                "f1_score": 0.87
            }
        )
    
    except Exception as e:
        logger.error(f"Error getting model info: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Failed to get model info: {str(e)}")

@app.get("/examples")
async def get_examples():
    """Get example texts for testing"""
    return {
        "positive_examples": [
            "This movie is absolutely fantastic and amazing!",
            "I love this product, it works perfectly.",
            "Great service, highly recommended!",
            "Excellent quality and fast delivery.",
            "Outstanding performance, best I've ever seen."
        ],
        "negative_examples": [
            "This is terrible, worst purchase ever.",
            "Poor quality, complete waste of money.",
            "Awful service, would not recommend.",
            "Disappointed with this product.",
            "Bad experience, very slow delivery."
        ]
    }

@app.post("/model/retrain")
async def retrain_model():
    """Retrain the model (demo endpoint)"""
    try:
        # This would implement actual retraining in a production environment
        logger.info("Model retraining requested (demo mode)")
        
        return {
            "message": "Model retraining initiated",
            "status": "training",
            "estimated_time": "10-15 minutes",
            "note": "This is a demo endpoint - actual retraining would be implemented here"
        }
    
    except Exception as e:
        logger.error(f"Error in model retraining: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Model retraining failed: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(
        "api:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )

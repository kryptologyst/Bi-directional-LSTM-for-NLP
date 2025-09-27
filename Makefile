# Makefile for BiLSTM Text Classifier

.PHONY: help install test train demo web api clean setup

# Default target
help:
	@echo "BiLSTM Text Classifier - Available commands:"
	@echo ""
	@echo "Setup & Installation:"
	@echo "  setup     - Run initial project setup"
	@echo "  install   - Install dependencies"
	@echo ""
	@echo "Development:"
	@echo "  test      - Run system tests"
	@echo "  demo      - Run demo script"
	@echo "  train     - Train the model"
	@echo ""
	@echo "Applications:"
	@echo "  web       - Start Streamlit web interface"
	@echo "  api       - Start FastAPI server"
	@echo "  docker    - Run with Docker Compose"
	@echo ""
	@echo "Utilities:"
	@echo "  clean     - Clean temporary files"
	@echo "  format    - Format code with black"
	@echo "  lint      - Run linting checks"

# Setup
setup:
	@echo "🚀 Setting up BiLSTM Text Classifier..."
	python setup.py

# Installation
install:
	@echo "📦 Installing dependencies..."
	pip install -r requirements.txt

# Testing
test:
	@echo "🧪 Running tests..."
	python test_system.py

# Demo
demo:
	@echo "🎬 Running demo..."
	python demo.py

# Training
train:
	@echo "🏋️ Training model..."
	python modern_bilstm.py

# Web interface
web:
	@echo "🌐 Starting Streamlit web interface..."
	streamlit run app.py

# API server
api:
	@echo "🔌 Starting FastAPI server..."
	python api.py

# Docker
docker:
	@echo "🐳 Starting with Docker Compose..."
	docker-compose up --build

# Clean up
clean:
	@echo "🧹 Cleaning temporary files..."
	find . -type f -name "*.pyc" -delete
	find . -type d -name "__pycache__" -delete
	find . -type f -name "*.log" -delete
	rm -rf .pytest_cache/
	rm -rf models/*.pth
	rm -rf logs/*.log

# Code formatting
format:
	@echo "🎨 Formatting code..."
	black *.py

# Linting
lint:
	@echo "🔍 Running linting checks..."
	flake8 *.py
	pylint *.py

# Development mode (run all services)
dev: web api

# Production mode
prod:
	@echo "🚀 Starting production services..."
	docker-compose -f docker-compose.yml up -d

# Stop services
stop:
	@echo "🛑 Stopping services..."
	docker-compose down

# Show logs
logs:
	@echo "📋 Showing logs..."
	docker-compose logs -f

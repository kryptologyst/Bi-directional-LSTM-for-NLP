#!/usr/bin/env python3
"""
Setup script for BiLSTM Text Classifier project
"""

import subprocess
import sys
import os
from pathlib import Path

def run_command(command, description):
    """Run a command and handle errors"""
    print(f"🔄 {description}...")
    try:
        result = subprocess.run(command, shell=True, check=True, capture_output=True, text=True)
        print(f"✅ {description} completed successfully")
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ {description} failed: {e}")
        print(f"Error output: {e.stderr}")
        return False

def create_directories():
    """Create necessary directories"""
    directories = [
        "models",
        "logs", 
        "configs",
        "data",
        "tests",
        "notebooks"
    ]
    
    for directory in directories:
        Path(directory).mkdir(exist_ok=True)
        print(f"📁 Created directory: {directory}")

def install_dependencies():
    """Install Python dependencies"""
    return run_command("pip install -r requirements.txt", "Installing dependencies")

def setup_git():
    """Initialize git repository if not already done"""
    if not Path(".git").exists():
        run_command("git init", "Initializing git repository")
        run_command("git add .", "Adding files to git")
        run_command('git commit -m "Initial commit: BiLSTM Text Classifier"', "Creating initial commit")
    else:
        print("📝 Git repository already exists")

def create_gitignore():
    """Create .gitignore file"""
    gitignore_content = """
# Python
__pycache__/
*.py[cod]
*$py.class
*.so
.Python
build/
develop-eggs/
dist/
downloads/
eggs/
.eggs/
lib/
lib64/
parts/
sdist/
var/
wheels/
*.egg-info/
.installed.cfg
*.egg

# Virtual environments
venv/
env/
ENV/

# IDE
.vscode/
.idea/
*.swp
*.swo

# OS
.DS_Store
Thumbs.db

# Model files
*.pth
*.pt
*.pkl
*.h5

# Logs
*.log
logs/

# Data files
*.csv
*.json
*.txt
data/

# Jupyter
.ipynb_checkpoints/

# Streamlit
.streamlit/

# Environment variables
.env
.env.local

# Temporary files
*.tmp
*.temp
"""
    
    with open(".gitignore", "w") as f:
        f.write(gitignore_content)
    print("📝 Created .gitignore file")

def main():
    """Main setup function"""
    print("🚀 Setting up BiLSTM Text Classifier project...")
    
    # Create directories
    create_directories()
    
    # Create .gitignore
    create_gitignore()
    
    # Install dependencies
    if not install_dependencies():
        print("❌ Setup failed during dependency installation")
        return False
    
    # Setup git
    setup_git()
    
    print("\n🎉 Setup completed successfully!")
    print("\nNext steps:")
    print("1. Run 'python modern_bilstm.py' to train the model")
    print("2. Run 'streamlit run app.py' to start the web interface")
    print("3. Run 'python api.py' to start the API server")
    print("4. Check README.md for detailed usage instructions")
    
    return True

if __name__ == "__main__":
    success = main()
    sys.exit(0 if success else 1)

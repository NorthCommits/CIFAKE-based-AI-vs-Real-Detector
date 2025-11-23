#!/bin/bash

set -e

echo "Setting up CIFAKE AI-vs-Real Detector environment..."

# Check Python version
python_version=$(python3 --version 2>&1 | awk '{print $2}' | cut -d. -f1,2)
required_version="3.10"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "Error: Python 3.10+ required. Found: $python_version"
    exit 1
fi

# Create virtual environment
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Upgrade pip
echo "Upgrading pip..."
pip install --upgrade pip

# Install dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# Check for .env file
if [ ! -f ".env" ]; then
    echo "Warning: .env file not found. Creating from .env.example..."
    if [ -f ".env.example" ]; then
        cp .env.example .env
        echo "Please edit .env and add your OPENAI_API_KEY"
    else
        echo "Error: .env.example not found"
        exit 1
    fi
fi

# Validate OpenAI API key
echo "Validating OpenAI API configuration..."
source .env
if [ -z "$OPENAI_API_KEY" ] || [ "$OPENAI_API_KEY" = "your_openai_api_key_here" ]; then
    echo "Warning: OPENAI_API_KEY not set in .env file"
    echo "Please edit .env and add your OpenAI API key"
else
    echo "OpenAI API key found in .env"
fi

# Create necessary directories
echo "Creating necessary directories..."
mkdir -p data/processed logs models tests

# Create .gitkeep files
touch data/processed/.gitkeep logs/.gitkeep models/.gitkeep

echo ""
echo "Setup complete!"
echo ""
echo "Next steps:"
echo "1. Activate the environment: source venv/bin/activate"
echo "2. Edit .env and add your OPENAI_API_KEY"
echo "3. Run: python scripts/run_extract_embeddings.py --data-dir data/raw --out data/processed"


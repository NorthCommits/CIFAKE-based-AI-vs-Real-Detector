# Quick Start Guide

## Initial Setup

1. **Set up environment:**
```bash
bash scripts/setup_env.sh
```

2. **Activate virtual environment:**
```bash
source venv/bin/activate
```

3. **Verify OpenAI API key:**
   - Check that `.env` file exists and contains your `OPENAI_API_KEY`
   - The setup script should have created this from `.env.example`

## Running the Pipeline

### Step 1: Extract Embeddings

Extract OpenAI Vision embeddings for all images (this may take a while and use API credits):

```bash
python scripts/run_extract_embeddings.py --data-dir data/raw --out data/processed
```

For testing with a small sample:
```bash
python scripts/run_extract_embeddings.py --data-dir data/raw --out data/processed --limit 100
```

**Note:** Embeddings are cached by image hash, so re-running will only call the API for new images.

### Step 2: Train Models

Train all models (Logistic Regression, XGBoost, optional MLP):

```bash
bash scripts/run_train.sh
```

Or use the Python script directly:
```bash
python scripts/run_train.py --model all
```

To train a specific model:
```bash
python scripts/run_train.py --model logistic_regression
```

### Step 3: Run Streamlit UI

Launch the interactive UI:

```bash
bash scripts/run_streamlit.sh
```

Then open your browser to `http://localhost:8501`

### Step 4: Evaluate Robustness (Optional)

Test model performance on perturbed images:

```bash
bash scripts/evaluate_robustness.sh
```

## Testing

Run smoke tests:

```bash
bash scripts/smoke_test.sh
```

Run full test suite:

```bash
pytest tests/ -v
```

## Troubleshooting

### OpenAI API Issues

- Verify your API key is set in `.env`
- Check your API quota/credits
- The embedding extraction uses a workaround (vision description + text embedding) which may have different costs than direct embeddings

### Model Training Issues

- Ensure features are extracted first
- Check that `data/processed/train_features.npy` and `data/processed/test_features.npy` exist
- MLP training requires PyTorch; if it fails, other models will still work

### Memory Issues

- Use `--limit` flag during embedding extraction to process smaller batches
- XGBoost and Logistic Regression are memory-efficient
- MLP may require more memory

## Next Steps

- Explore the notebooks in `notebooks/` for detailed analysis
- Check `logs/` for training metrics and reports
- Inspect trained models in `models/` directory


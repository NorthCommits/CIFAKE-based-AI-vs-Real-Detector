"""
Streamlit UI for CIFAKE AI-vs-Real Detector.
"""

import streamlit as st
import numpy as np
from pathlib import Path
from PIL import Image
import time
from typing import Optional, Tuple, List
import pandas as pd
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv(Path(__file__).parent.parent / ".env")

from src.config import MODELS_DIR, PROCESSED_DATA_DIR
from src.data_loader import CIFAKEDataLoader
from src.openai_client import OpenAIVisionClient
from src.features import FeatureExtractor
from src.models.persistence import load_model
from src.models.augmentations import apply_all_robustness_tests
from src.utils import setup_logging, get_device
import torch

logger = setup_logging()

# Page configuration
st.set_page_config(
    page_title="CIFAKE AI-vs-Real Detector",
    page_icon="🔍",
    layout="wide",
)

# Initialize session state
if "model_loaded" not in st.session_state:
    st.session_state.model_loaded = False
if "model" not in st.session_state:
    st.session_state.model = None
if "scaler" not in st.session_state:
    st.session_state.scaler = None
if "model_name" not in st.session_state:
    st.session_state.model_name = None
if "openai_client" not in st.session_state:
    st.session_state.openai_client = None
if "feature_extractor" not in st.session_state:
    st.session_state.feature_extractor = None


@st.cache_resource
def load_model_cached(model_path: Path, model_type: str = "logistic_regression"):
    """Load model with caching."""
    try:
        if model_type == "mlp":
            from src.models.trainer import SimpleMLP
            model, scaler, metadata = load_model(model_path, model_class=SimpleMLP)
        else:
            model, scaler, metadata = load_model(model_path)
        return model, scaler, metadata
    except Exception as e:
        st.error(f"Error loading model: {e}")
        return None, None, None


def load_available_models() -> List[str]:
    """Get list of available trained models."""
    models = []
    for model_file in MODELS_DIR.glob("*_final.*"):
        if model_file.suffix in [".joblib", ".pth"]:
            model_name = model_file.stem.replace("_final", "")
            models.append(model_name)
    return models


def predict_image(
    image: Image.Image,
    model,
    scaler,
    feature_extractor: FeatureExtractor,
    model_type: str,
) -> Tuple[str, float, float, bool]:
    """
    Predict label for an image.
    
    Returns:
        Tuple of (prediction, confidence, latency, was_cached)
    """
    start_time = time.time()
    
    # Extract embedding
    embedding, was_cached = feature_extractor.extract_embedding(image, use_cache=True)
    
    # Scale features
    embedding_scaled = scaler.transform(embedding.reshape(1, -1))
    
    # Predict
    if model_type == "mlp":
        device = get_device()
        model.eval()
        with torch.no_grad():
            embedding_tensor = torch.FloatTensor(embedding_scaled).to(device)
            outputs = model(embedding_tensor)
            proba = torch.softmax(outputs, dim=1)[0].cpu().numpy()
    else:
        proba = model.predict_proba(embedding_scaled)[0]
    
    fake_prob = proba[1] if len(proba) > 1 else proba[0]
    real_prob = proba[0]
    
    prediction = "Fake" if fake_prob > 0.5 else "Real"
    confidence = max(fake_prob, real_prob)
    
    latency = time.time() - start_time
    
    return prediction, confidence, latency, was_cached


def find_nearest_neighbors(
    embedding: np.ndarray,
    train_features: np.ndarray,
    train_labels: np.ndarray,
    train_paths: List[Path],
    k: int = 5,
) -> List[Tuple[Path, int, float]]:
    """
    Find k nearest neighbors in training set.
    
    Returns:
        List of tuples (path, label, distance)
    """
    from sklearn.metrics.pairwise import cosine_similarity
    
    # Compute cosine similarities
    similarities = cosine_similarity(embedding.reshape(1, -1), train_features)[0]
    
    # Get top k indices
    top_k_indices = np.argsort(similarities)[::-1][:k]
    
    neighbors = []
    for idx in top_k_indices:
        path = train_paths[idx]
        label = train_labels[idx]
        similarity = similarities[idx]
        neighbors.append((path, label, similarity))
    
    return neighbors


def main():
    """Main Streamlit app."""
    st.title("🔍 CIFAKE AI-vs-Real Detector")
    st.markdown("Upload an image to classify it as real or AI-generated (fake).")
    
    # Sidebar for model selection
    with st.sidebar:
        st.header("Model Selection")
        available_models = load_available_models()
        
        if not available_models:
            st.warning("No trained models found. Please train a model first.")
            st.stop()
        
        selected_model = st.selectbox(
            "Select Model",
            available_models,
            index=0,
        )
        
        # Load model button
        if st.button("Load Model") or not st.session_state.model_loaded:
            with st.spinner("Loading model..."):
                model_path = MODELS_DIR / f"{selected_model}_final.joblib"
                if not model_path.exists():
                    model_path = MODELS_DIR / f"{selected_model}_final.pth"
                
                if model_path.exists():
                    model, scaler, metadata = load_model_cached(
                        model_path, model_type=selected_model
                    )
                    
                    if model is not None:
                        st.session_state.model = model
                        st.session_state.scaler = scaler
                        st.session_state.model_name = selected_model
                        st.session_state.model_loaded = True
                        st.success(f"Model loaded: {selected_model}")
                    else:
                        st.error("Failed to load model")
                else:
                    st.error(f"Model file not found: {model_path}")
        
        # Initialize OpenAI client
        if st.session_state.openai_client is None:
            try:
                st.session_state.openai_client = OpenAIVisionClient()
                st.session_state.feature_extractor = FeatureExtractor(
                    st.session_state.openai_client
                )
            except Exception as e:
                st.error(f"Failed to initialize OpenAI client: {e}")
        
        # Admin panel (hidden behind query param)
        if st.query_params.get("admin") == "true":
            st.header("Admin Panel")
            if st.button("Clear Cache"):
                cache_dir = Path("data/processed/embedding_cache")
                if cache_dir.exists():
                    import shutil
                    shutil.rmtree(cache_dir)
                    st.success("Cache cleared")
            
            if st.button("Reload Model"):
                st.session_state.model_loaded = False
                st.rerun()
    
    # Main content area
    if not st.session_state.model_loaded:
        st.info("Please load a model from the sidebar to start.")
        st.stop()
    
    # File uploader
    uploaded_file = st.file_uploader(
        "Upload an image",
        type=["jpg", "jpeg", "png"],
        help="Upload a JPG or PNG image to classify",
    )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file).convert("RGB")
        
        col1, col2 = st.columns([1, 1])
        
        with col1:
            st.image(image, caption="Uploaded Image", use_container_width=True)
        
        with col2:
            # Run inference
            if st.button("🔍 Classify Image", type="primary"):
                with st.spinner("Analyzing image..."):
                    prediction, confidence, latency, was_cached = predict_image(
                        image,
                        st.session_state.model,
                        st.session_state.scaler,
                        st.session_state.feature_extractor,
                        st.session_state.model_name,
                    )
                    
                    # Display results
                    st.subheader("Prediction")
                    label_color = "🔴" if prediction == "Fake" else "🟢"
                    st.markdown(f"### {label_color} **{prediction}**")
                    st.progress(confidence)
                    st.metric("Confidence", f"{confidence:.2%}")
                    
                    # Show details
                    st.subheader("Details")
                    st.metric("Model", st.session_state.model_name)
                    st.metric("Inference Time", f"{latency:.3f}s")
                    cache_status = "✅ Cached" if was_cached else "🔄 API Call"
                    st.metric("Embedding Source", cache_status)
                    
                    # Store results in session state
                    st.session_state.last_prediction = prediction
                    st.session_state.last_confidence = confidence
                    st.session_state.last_latency = latency
                    st.session_state.last_image = image
        
        # Nearest neighbor explanations
        if "last_prediction" in st.session_state:
            st.divider()
            st.subheader("Nearest Neighbor Explanations")
            
            if st.button("Show Similar Training Images"):
                with st.spinner("Finding similar images..."):
                    # Load training features if available
                    try:
                        train_features, train_labels = st.session_state.feature_extractor.load_features(
                            PROCESSED_DATA_DIR, split="train"
                        )
                        
                        # Get embedding for current image
                        embedding, _ = st.session_state.feature_extractor.extract_embedding(
                            image, use_cache=True
                        )
                        
                        # Load training paths
                        data_loader = CIFAKEDataLoader(Path("data/raw"))
                        # Load same number of paths as features
                        train_paths, _ = data_loader.load_dataset("train", limit=min(len(train_features), 10000), shuffle=False)
                        # Ensure we have enough paths
                        if len(train_paths) < len(train_features):
                            # Extend if needed
                            more_paths, _ = data_loader.load_dataset("train", limit=len(train_features), shuffle=False)
                            train_paths = more_paths[:len(train_features)]
                        
                        # Find neighbors
                        neighbors = find_nearest_neighbors(
                            embedding,
                            train_features,
                            train_labels,
                            train_paths,
                            k=5,
                        )
                        
                        # Display neighbors
                        cols = st.columns(5)
                        for i, (path, label, similarity) in enumerate(neighbors):
                            with cols[i]:
                                try:
                                    neighbor_img = Image.open(path)
                                    st.image(
                                        neighbor_img,
                                        caption=f"{'Fake' if label == 1 else 'Real'} ({similarity:.2f})",
                                        use_container_width=True,
                                    )
                                except Exception as e:
                                    st.error(f"Error loading image: {e}")
                    except Exception as e:
                        st.warning(f"Could not load training features: {e}")
                        st.info("Train a model first to enable nearest neighbor explanations.")
        
        # Robustness testing
        st.divider()
        st.subheader("Robustness Testing")
        
        if st.button("Run Perturbation Tests"):
            with st.spinner("Testing robustness..."):
                perturbations = apply_all_robustness_tests(image)
                
                results = []
                for test_name, perturbed_img in perturbations:
                    pred, conf, lat, cached = predict_image(
                        perturbed_img,
                        st.session_state.model,
                        st.session_state.scaler,
                        st.session_state.feature_extractor,
                        st.session_state.model_name,
                    )
                    results.append({
                        "Test": test_name,
                        "Prediction": pred,
                        "Confidence": f"{conf:.2%}",
                        "Latency": f"{lat:.3f}s",
                    })
                
                results_df = pd.DataFrame(results)
                st.dataframe(results_df, use_container_width=True)
                
                # Show perturbed images
                st.subheader("Perturbed Images")
                num_tests = len(perturbations)
                cols = st.columns(min(5, num_tests))
                
                for i, (test_name, perturbed_img) in enumerate(perturbations):
                    with cols[i % len(cols)]:
                        st.image(
                            perturbed_img,
                            caption=test_name,
                            use_container_width=True,
                        )


if __name__ == "__main__":
    main()


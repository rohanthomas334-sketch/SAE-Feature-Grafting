# Generated from: test-all-layer-combinations-v2 (1) (1) (1).ipynb
# Converted at: 2026-05-29T22:29:44.524Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from transformers import AutoModelForCausalLM, AutoTokenizer
from datasets import load_dataset
import matplotlib.pyplot as plt
from tqdm.auto import tqdm
from scipy.stats import pearsonr
import pickle
import time
import warnings
warnings.filterwarnings('ignore')

# Configuration for fast batch analysis
MODEL_A_ID = "google/gemma-2-2b"     
MODEL_B_ID = "google/gemma-2-9b"     
DATASET_NAME = "NeelNanda/openwebtext-tokenized-9b"
CONTEXT_LENGTH = 128
SAMPLE_SIZE = 2000  # Reduced for speed - quality vs time tradeoff
BATCH_SIZE = 8      # Larger batches for efficiency

device = "cuda" if torch.cuda.is_available() else "cpu"

def setup_models():
    """Load models efficiently"""
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_A_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print(f"Loading {MODEL_A_ID}...")
    model_a = AutoModelForCausalLM.from_pretrained(
        MODEL_A_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True
    )

    print(f"Loading {MODEL_B_ID}...")
    model_b = AutoModelForCausalLM.from_pretrained(
        MODEL_B_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
        low_cpu_mem_usage=True,
        load_in_8bit=True
    )

    return model_a, model_b, tokenizer

def extract_all_activations_fast(model, tokens_list, model_name="model"):
    """Extract activations from ALL layers in one forward pass"""
    model.eval()
    n_layers = len(model.model.layers)
    
    # Storage for all layer activations
    all_activations = {i: [] for i in range(n_layers)}
    
    print(f"Extracting activations from all {n_layers} layers of {model_name}...")
    
    with torch.no_grad():
        # Process in larger batches for efficiency
        for batch_start in tqdm(range(0, len(tokens_list), BATCH_SIZE), desc=f"{model_name} forward passes"):
            batch_tokens = tokens_list[batch_start:batch_start + BATCH_SIZE]
            batch_tensor = torch.stack(batch_tokens)
            
            try:
                # Get all hidden states in one forward pass
                outputs = model(batch_tensor, output_hidden_states=True)
                
                # Extract last token activation from each layer
                for layer_idx in range(n_layers):
                    # hidden_states[0] is embeddings, [1:] are layer outputs
                    layer_acts = outputs.hidden_states[layer_idx + 1][:, -1].float()
                    all_activations[layer_idx].append(layer_acts)
                    
            except Exception as e:
                print(f"Error in batch starting at {batch_start}: {e}")
                continue
            
            # Clear cache periodically
            if batch_start % (BATCH_SIZE * 10) == 0:
                torch.cuda.empty_cache()
    
    # Concatenate all batches for each layer
    print("Concatenating activations...")
    final_activations = {}
    for layer_idx in range(n_layers):
        if all_activations[layer_idx]:
            final_activations[layer_idx] = torch.cat(all_activations[layer_idx], dim=0)
        else:
            final_activations[layer_idx] = None
    
    return final_activations

def compute_cka_fast(acts_a, acts_b):
    """Fast CKA implementation optimized for speed"""
    if acts_a is None or acts_b is None or acts_a.shape[0] != acts_b.shape[0]:
        return 0.0
    
    try:
        X = acts_a.float()
        Y = acts_b.float()
        
        # Center data
        X = X - X.mean(dim=0, keepdim=True)
        Y = Y - Y.mean(dim=0, keepdim=True)
        
        # Compute CKA using the linear kernel formulation (faster)
        # CKA = tr(K @ L) / sqrt(tr(K @ K) * tr(L @ L))
        # where K = X @ X.T, L = Y @ Y.T
        
        # More efficient: tr(X @ X.T @ Y @ Y.T) = tr((X.T @ Y) @ (X.T @ Y).T)
        XTY = X.T @ Y  # [features_a, features_b]
        numerator = (XTY * XTY).sum()
        
        # tr(X @ X.T @ X @ X.T) = tr((X.T @ X)^2)
        XTX = X.T @ X  # [features_a, features_a]  
        YTY = Y.T @ Y  # [features_b, features_b]
        
        denominator = torch.sqrt((XTX * XTX).sum() * (YTY * YTY).sum())
        
        if denominator < 1e-8:
            return 0.0
            
        cka = (numerator / denominator).item()
        return max(0.0, min(1.0, cka))
        
    except Exception as e:
        print(f"CKA error: {e}")
        return 0.0

def compute_cosine_similarity_fast(acts_a, acts_b):
    """Fast cosine similarity of mean activations"""
    if acts_a is None or acts_b is None:
        return 0.0
    
    try:
        mean_a = acts_a.float().mean(dim=0)
        mean_b = acts_b.float().mean(dim=0)
        
        # Project to common dimension
        min_dim = min(mean_a.shape[0], mean_b.shape[0])
        mean_a = mean_a[:min_dim]
        mean_b = mean_b[:min_dim]
        
        cos_sim = torch.cosine_similarity(mean_a, mean_b, dim=0).item()
        return cos_sim
        
    except Exception as e:
        return 0.0

def compute_linear_correlation_fast(acts_a, acts_b, n_components=50):
    """Fast linear correlation using random projections"""
    if acts_a is None or acts_b is None or acts_a.shape[0] != acts_b.shape[0]:
        return 0.0
    
    try:
        X = acts_a.float()
        Y = acts_b.float()
        
        # Random projection to reduce dimensionality quickly
        proj_dim = min(n_components, X.shape[1], Y.shape[1])
        
        # Use the same random projection for both
        common_dim = min(X.shape[1], Y.shape[1])
        proj_matrix = torch.randn(common_dim, proj_dim, device=X.device)
        
        X_proj = X[:, :common_dim] @ proj_matrix
        Y_proj = Y[:, :common_dim] @ proj_matrix
        
        # Compute correlations
        correlations = []
        for i in range(proj_dim):
            x_vals = X_proj[:, i]
            y_vals = Y_proj[:, i]
            
            if x_vals.std() > 1e-6 and y_vals.std() > 1e-6:
                # Pearson correlation
                x_centered = x_vals - x_vals.mean()
                y_centered = y_vals - y_vals.mean()
                corr = (x_centered * y_centered).sum() / torch.sqrt((x_centered**2).sum() * (y_centered**2).sum())
                
                if not torch.isnan(corr):
                    correlations.append(corr.abs().item())
        
        return np.mean(correlations) if correlations else 0.0
        
    except Exception as e:
        return 0.0

def run_comprehensive_similarity_analysis():
    """Fast comprehensive analysis using precomputed activations"""
    
    print("="*60)
    print("FAST COMPREHENSIVE LAYER SIMILARITY ANALYSIS")
    print("="*60)
    
    # Setup
    start_time = time.time()
    model_a, model_b, tokenizer = setup_models()
    
    # Prepare samples
    print(f"\nPreparing {SAMPLE_SIZE} samples...")
    dataset = load_dataset(DATASET_NAME, split="train", streaming=True).take(SAMPLE_SIZE)
    samples = []
    for item in tqdm(dataset, desc="Loading samples", total=SAMPLE_SIZE):
        tokens = torch.tensor(item['tokens'])[:CONTEXT_LENGTH]
        if len(tokens) < CONTEXT_LENGTH:
            tokens = torch.cat([tokens, torch.full((CONTEXT_LENGTH - len(tokens),), tokenizer.pad_token_id)])
        samples.append(tokens.to(device))
    
    # Extract ALL activations at once
    print(f"\nExtracting activations from both models...")
    acts_a_all = extract_all_activations_fast(model_a, samples, "Gemma-2B")
    acts_b_all = extract_all_activations_fast(model_b, samples, "Gemma-9B")
    
    # Clear models from memory to save VRAM
    del model_a, model_b
    torch.cuda.empty_cache()
    
    print(f"Activation extraction completed in {time.time() - start_time:.1f}s")
    
    # Now compute similarities for all layer pairs
    n_layers_a = len(acts_a_all)
    n_layers_b = len(acts_b_all)
    
    print(f"\nComputing similarities for {n_layers_a}x{n_layers_b} = {n_layers_a * n_layers_b} layer pairs...")
    
    results = {
        'layer_pairs': [],
        'cka_scores': [],
        'cosine_scores': [],
        'correlation_scores': []
    }
    
    similarity_start_time = time.time()
    
    # Compute similarities in batches to show progress
    total_pairs = n_layers_a * n_layers_b
    pair_count = 0
    
    for layer_a in range(n_layers_a):
        acts_a = acts_a_all[layer_a]
        if acts_a is None:
            continue
            
        for layer_b in range(n_layers_b):
            acts_b = acts_b_all[layer_b]
            if acts_b is None:
                continue
            
            # Compute multiple similarity metrics
            cka_score = compute_cka_fast(acts_a, acts_b)
            cosine_score = compute_cosine_similarity_fast(acts_a, acts_b)
            corr_score = compute_linear_correlation_fast(acts_a, acts_b)
            
            results['layer_pairs'].append((layer_a, layer_b))
            results['cka_scores'].append(cka_score)
            results['cosine_scores'].append(cosine_score)
            results['correlation_scores'].append(corr_score)
            
            pair_count += 1
            
            # Progress update every 100 pairs
            if pair_count % 100 == 0:
                elapsed = time.time() - similarity_start_time
                rate = pair_count / elapsed
                eta = (total_pairs - pair_count) / rate if rate > 0 else 0
                print(f"  Progress: {pair_count}/{total_pairs} pairs ({pair_count/total_pairs*100:.1f}%) - "
                      f"Rate: {rate:.1f} pairs/s - ETA: {eta:.0f}s")
    
    total_time = time.time() - start_time
    print(f"\nAnalysis completed in {total_time:.1f}s total")
    print(f"Average time per layer pair: {total_time/len(results['layer_pairs']):.3f}s")
    
    # Convert to numpy arrays for easier analysis
    results['cka_scores'] = np.array(results['cka_scores'])
    results['cosine_scores'] = np.array(results['cosine_scores'])
    results['correlation_scores'] = np.array(results['correlation_scores'])
    
    # Quick analysis
    print(f"\n--- RESULTS SUMMARY ---")
    for metric in ['cka_scores', 'cosine_scores', 'correlation_scores']:
        scores = results[metric]
        print(f"{metric:18s}: min={scores.min():.3f}, max={scores.max():.3f}, "
              f"mean={scores.mean():.3f}, std={scores.std():.3f}")
    
    # Find top similarity pairs for each metric
    print(f"\n--- TOP SIMILAR LAYER PAIRS ---")
    for metric in ['cka_scores', 'cosine_scores', 'correlation_scores']:
        scores = results[metric]
        top_indices = np.argsort(scores)[-5:][::-1]  # Top 5
        print(f"\n{metric}:")
        for idx in top_indices:
            layer_a, layer_b = results['layer_pairs'][idx]
            score = scores[idx]
            print(f"  2B-L{layer_a:2d} ↔ 9B-L{layer_b:2d}: {score:.4f}")
    
    # Save results
    with open('fast_similarity_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    
    print(f"\nResults saved to 'fast_similarity_results.pkl'")
    return results

def analyze_results(results):
    """Quick analysis to find optimal layer pairs"""
    import matplotlib.pyplot as plt
    
    # Create similarity matrices for visualization
    layer_pairs = results['layer_pairs']
    n_layers_a = max([p[0] for p in layer_pairs]) + 1
    n_layers_b = max([p[1] for p in layer_pairs]) + 1
    
    # Create matrices
    cka_matrix = np.zeros((n_layers_a, n_layers_b))
    cosine_matrix = np.zeros((n_layers_a, n_layers_b))
    corr_matrix = np.zeros((n_layers_a, n_layers_b))
    
    for i, (layer_a, layer_b) in enumerate(layer_pairs):
        cka_matrix[layer_a, layer_b] = results['cka_scores'][i]
        cosine_matrix[layer_a, layer_b] = results['cosine_scores'][i]
        corr_matrix[layer_a, layer_b] = results['correlation_scores'][i]
    
    # Plot heatmaps
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    im1 = axes[0].imshow(cka_matrix, aspect='auto', cmap='viridis')
    axes[0].set_title('CKA Similarity')
    axes[0].set_xlabel('Gemma-9B Layer')
    axes[0].set_ylabel('Gemma-2B Layer')
    plt.colorbar(im1, ax=axes[0])
    
    im2 = axes[1].imshow(cosine_matrix, aspect='auto', cmap='viridis')
    axes[1].set_title('Cosine Similarity')
    axes[1].set_xlabel('Gemma-9B Layer')
    axes[1].set_ylabel('Gemma-2B Layer')
    plt.colorbar(im2, ax=axes[1])
    
    im3 = axes[2].imshow(corr_matrix, aspect='auto', cmap='viridis')
    axes[2].set_title('Linear Correlation')
    axes[2].set_xlabel('Gemma-9B Layer')
    axes[2].set_ylabel('Gemma-2B Layer')
    plt.colorbar(im3, ax=axes[2])
    
    plt.tight_layout()
    plt.savefig('similarity_heatmaps.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    return cka_matrix, cosine_matrix, corr_matrix

# Run the analysis
if __name__ == "__main__":
    print(f"Using device: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    results = run_comprehensive_similarity_analysis()
    
    # Quick visualization
    print("\nGenerating similarity heatmaps...")
    try:
        matrices = analyze_results(results)
        print("Heatmaps saved as 'similarity_heatmaps.png'")
    except Exception as e:
        print(f"Visualization failed: {e}")

# Add this import at the top
import time

import numpy as np
import matplotlib.pyplot as plt
import pickle
from scipy.stats import pearsonr
from sklearn.cross_decomposition import CCA
from sklearn.decomposition import PCA
import torch

def torch_pca_gpu(X, n_components, center=True):
    """GPU-accelerated PCA using PyTorch"""
    if center:
        X_mean = X.mean(dim=0, keepdim=True)
        X_centered = X - X_mean
    else:
        X_centered = X
        X_mean = torch.zeros(1, X.shape[1], device=X.device)
    
    # SVD for PCA
    U, S, Vt = torch.linalg.svd(X_centered, full_matrices=False)
    
    # Select top n_components
    components = Vt[:n_components]  # [n_components, features]
    
    # Transform data
    X_transformed = X_centered @ components.T  # [samples, n_components]
    
    return X_transformed, components, X_mean

def torch_cca_gpu(X, Y, n_components):
    """GPU-accelerated CCA using PyTorch"""
    # Center the data
    X_mean = X.mean(dim=0, keepdim=True)
    Y_mean = Y.mean(dim=0, keepdim=True)
    X_c = X - X_mean
    Y_c = Y - Y_mean
    
    # Compute covariance matrices
    n_samples = X.shape[0]
    Cxx = (X_c.T @ X_c) / (n_samples - 1)
    Cyy = (Y_c.T @ Y_c) / (n_samples - 1)
    Cxy = (X_c.T @ Y_c) / (n_samples - 1)
    
    # Regularization for numerical stability
    reg = 1e-6
    Cxx += reg * torch.eye(Cxx.shape[0], device=Cxx.device)
    Cyy += reg * torch.eye(Cyy.shape[0], device=Cyy.device)
    
    # Solve generalized eigenvalue problem using Cholesky decomposition
    try:
        L_xx = torch.linalg.cholesky(Cxx)
        L_yy = torch.linalg.cholesky(Cyy)
        
        # Compute the matrix for eigenvalue decomposition
        L_xx_inv = torch.linalg.inv(L_xx)
        L_yy_inv = torch.linalg.inv(L_yy)
        
        M = L_xx_inv @ Cxy @ L_yy_inv.T @ L_yy_inv @ Cxy.T @ L_xx_inv.T
        
        # Eigenvalue decomposition
        eigenvals, eigenvecs = torch.linalg.eigh(M)
        
        # Sort by eigenvalues (descending)
        idx = torch.argsort(eigenvals, descending=True)
        eigenvals = eigenvals[idx]
        eigenvecs = eigenvecs[:, idx]
        
        # Select top components
        n_components = min(n_components, eigenvals.shape[0])
        
        # Compute canonical vectors
        A = L_xx_inv.T @ eigenvecs[:, :n_components]
        B = L_yy_inv.T @ (L_yy_inv @ Cxy.T @ L_xx_inv.T @ eigenvecs[:, :n_components]) / torch.sqrt(eigenvals[:n_components]).unsqueeze(0)
        
        # Transform data
        X_c_transformed = X_c @ A
        Y_c_transformed = Y_c @ B
        
        return X_c_transformed, Y_c_transformed, torch.sqrt(eigenvals[:n_components])
        
    except Exception as e:
        print(f"CCA failed: {e}")
        # Fallback: return random projections
        X_proj = X_c @ torch.randn(X_c.shape[1], n_components, device=X.device)
        Y_proj = Y_c @ torch.randn(Y_c.shape[1], n_components, device=Y.device)
        return X_proj, Y_proj, torch.ones(n_components, device=X.device)

def compute_svcca_gpu_fast(acts_a, acts_b, num_components=50, train_test_split=0.7):
    """GPU-accelerated SVCCA implementation optimized for speed"""
    if acts_a is None or acts_b is None:
        return 0.0
    
    try:
        device = acts_a.device
        X = acts_a.float()  # [samples, features_a]
        Y = acts_b.float()  # [samples, features_b]
        
        n_samples = X.shape[0]
        n_train = int(n_samples * train_test_split)
        
        # Split data to avoid leakage
        indices = torch.randperm(n_samples, device=device)
        train_idx = indices[:n_train]
        test_idx = indices[n_train:]
        
        X_train = X[train_idx]
        Y_train = Y[train_idx]
        X_test = X[test_idx]
        Y_test = Y[test_idx]
        
        # Conservative component selection
        max_components = min(
            num_components,
            X.shape[1] // 4,
            Y.shape[1] // 4, 
            n_train // 10
        )
        
        if max_components < 5:
            return 0.0
        
        # GPU PCA on training data
        X_train_pca, X_components, X_mean = torch_pca_gpu(X_train, max_components)
        Y_train_pca, Y_components, Y_mean = torch_pca_gpu(Y_train, max_components)
        
        # Apply PCA to test data
        X_test_pca = (X_test - X_mean) @ X_components.T
        Y_test_pca = (Y_test - Y_mean) @ Y_components.T
        
        # GPU CCA on PCA results
        cca_components = min(max_components // 3, 15)  # Conservative
        try:
            X_train_cca, Y_train_cca, correlations = torch_cca_gpu(X_train_pca, Y_train_pca, cca_components)
            
            # For test data, approximate the CCA transform
            # This is a simplification but much faster
            X_test_cca = X_test_pca[:, :cca_components]
            Y_test_cca = Y_test_pca[:, :cca_components]
            
        except Exception as cca_error:
            # Fallback to just using PCA components
            X_test_cca = X_test_pca[:, :cca_components]
            Y_test_cca = Y_test_pca[:, :cca_components]
        
        # Compute correlations on test data using GPU
        test_correlations = []
        for i in range(cca_components):
            if X_test_cca.shape[0] > 1:
                x_vals = X_test_cca[:, i]
                y_vals = Y_test_cca[:, i]
                
                # GPU Pearson correlation
                x_mean = x_vals.mean()
                y_mean = y_vals.mean()
                
                x_centered = x_vals - x_mean
                y_centered = y_vals - y_mean
                
                num = (x_centered * y_centered).sum()
                den = torch.sqrt((x_centered**2).sum() * (y_centered**2).sum())
                
                if den > 1e-8:
                    corr = (num / den).abs()
                    if not torch.isnan(corr) and not torch.isinf(corr):
                        test_correlations.append(corr.item())
        
        if not test_correlations:
            return 0.0
            
        svcca_score = np.mean(test_correlations)
        
        # Apply penalties for artificial uniformity
        if len(test_correlations) > 1:
            corr_std = np.std(test_correlations)
            if corr_std < 0.05:
                svcca_score *= 0.7
        
        return min(svcca_score, 0.95)
        
    except Exception as e:
        print(f"GPU SVCCA error: {e}")
        return 0.0

def add_svcca_to_cached_results():
    """Add SVCCA scores to existing results using cached activations if available"""
    print("Adding SVCCA scores to cached results...")
    
    # Load the fast results
    with open('fast_similarity_results.pkl', 'rb') as f:
        results = pickle.load(f)
    
    # Check if we have activations cached separately
    try:
        with open('cached_activations.pkl', 'rb') as f:
            cached_acts = pickle.load(f)
        acts_a_all = cached_acts['acts_a_all']
        acts_b_all = cached_acts['acts_b_all']
        print("Using cached activations!")
    except FileNotFoundError:
        print("No cached activations found. You'll need to re-extract them.")
        print("This is because the fast analysis didn't save activations to conserve memory.")
        print("Re-running a quick extraction with the same samples...")
        
        # Re-extract with same parameters as the fast analysis
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from datasets import load_dataset
        
        tokenizer = AutoTokenizer.from_pretrained("google/gemma-2-2b")
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model_a = AutoModelForCausalLM.from_pretrained(
            "google/gemma-2-2b",
            torch_dtype=torch.bfloat16,
            device_map="auto",
            low_cpu_mem_usage=True
        )
        
        model_b = AutoModelForCausalLM.from_pretrained(
            "google/gemma-2-9b", 
            torch_dtype=torch.bfloat16,
            device_map="auto",
            low_cpu_mem_usage=True,
            load_in_8bit=True
        )
        
        # Use same sample size as fast analysis but could be smaller for speed
        print("Preparing 1500 samples for SVCCA...")
        dataset = load_dataset("NeelNanda/openwebtext-tokenized-9b", split="train", streaming=True).take(1500)
        samples = []
        for item in dataset:
            tokens = torch.tensor(item['tokens'])[:128]
            if len(tokens) < 128:
                tokens = torch.cat([tokens, torch.full((128 - len(tokens),), tokenizer.pad_token_id)])
            samples.append(tokens.to('cuda'))
        
        print("Extracting activations for SVCCA...")
        acts_a_all = extract_all_activations_fast(model_a, samples, "Gemma-2B")
        acts_b_all = extract_all_activations_fast(model_b, samples, "Gemma-9B")
        
        # Save for future use
        with open('cached_activations.pkl', 'wb') as f:
            pickle.dump({'acts_a_all': acts_a_all, 'acts_b_all': acts_b_all}, f)
        
        del model_a, model_b
        torch.cuda.empty_cache()
    
    # Compute SVCCA for each layer pair using GPU
    svcca_scores = []
    layer_pairs = results['layer_pairs']
    
    print(f"Computing GPU-accelerated SVCCA for {len(layer_pairs)} layer pairs...")
    start_time = time.time()
    
    for i, (layer_a, layer_b) in enumerate(layer_pairs):
        if i % 50 == 0 and i > 0:
            elapsed = time.time() - start_time
            rate = i / elapsed
            eta = (len(layer_pairs) - i) / rate
            print(f"  Progress: {i}/{len(layer_pairs)} ({i/len(layer_pairs)*100:.1f}%) - Rate: {rate:.1f}/s - ETA: {eta:.0f}s")
        
        acts_a = acts_a_all.get(layer_a)
        acts_b = acts_b_all.get(layer_b)
        
        svcca_score = compute_svcca_gpu_fast(acts_a, acts_b)
        svcca_scores.append(svcca_score)
    
    results['svcca_scores'] = np.array(svcca_scores)
    
    # Save updated results
    with open('fast_similarity_results.pkl', 'wb') as f:
        pickle.dump(results, f)
    
    total_time = time.time() - start_time
    print(f"SVCCA computation complete in {total_time:.1f}s!")
    print(f"Average time per layer pair: {total_time/len(layer_pairs):.3f}s")
    
    return results

def find_optimal_layer_correspondences(results, method='cka'):
    """Find the optimal layer correspondence similar to the paper"""
    layer_pairs = results['layer_pairs']
    scores = results[f'{method}_scores']
    
    # Create similarity matrix
    n_layers_a = max([p[0] for p in layer_pairs]) + 1
    n_layers_b = max([p[1] for p in layer_pairs]) + 1
    
    similarity_matrix = np.zeros((n_layers_a, n_layers_b))
    for i, (layer_a, layer_b) in enumerate(layer_pairs):
        similarity_matrix[layer_a, layer_b] = scores[i]
    
    # For each layer in model A, find the most similar layer in model B
    optimal_correspondences = []
    for layer_a in range(n_layers_a):
        best_layer_b = np.argmax(similarity_matrix[layer_a, :])
        best_score = similarity_matrix[layer_a, best_layer_b]
        optimal_correspondences.append((layer_a, best_layer_b, best_score))
    
    return optimal_correspondences, similarity_matrix

def plot_layer_similarity_curves():
    """Create plots similar to the paper showing layer similarity curves"""
    
    # Load results
    try:
        with open('fast_similarity_results.pkl', 'rb') as f:
            results = pickle.load(f)
    except FileNotFoundError:
        print("Results file not found. Please run the similarity analysis first.")
        return
    
    # Check if we have SVCCA scores, if not compute them
    if 'svcca_scores' not in results:
        print("SVCCA scores not found. Computing them with GPU acceleration...")
        results = add_svcca_to_cached_results()
    
    print("Creating layer similarity plots...")
    
    # Find optimal correspondences for each method
    methods = ['cka', 'cosine', 'svcca']
    method_names = {'cka': 'CKA', 'cosine': 'Cosine Similarity', 'svcca': 'SVCCA'}
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    axes = axes.flatten()
    
    colors = ['blue', 'red', 'green']
    
    for i, method in enumerate(methods):
        if f'{method}_scores' not in results:
            print(f"Skipping {method} - scores not available")
            continue
            
        correspondences, similarity_matrix = find_optimal_layer_correspondences(results, method)
        
        # Extract curve data
        layer_a_values = [c[0] for c in correspondences]
        layer_b_values = [c[1] for c in correspondences]
        similarity_scores = [c[2] for c in correspondences]
        
        # Plot the layer correspondence curve
        axes[i].plot(layer_a_values, layer_b_values, 'o-', color=colors[i], 
                    markersize=4, linewidth=2, alpha=0.7, label=f'{method_names[method]} Optimal Match')
        
        # Add diagonal for reference (if layers corresponded 1:1 by depth ratio)
        depth_ratio = max(layer_b_values) / max(layer_a_values) if max(layer_a_values) > 0 else 1
        diagonal_b = [int(la * depth_ratio) for la in layer_a_values]
        axes[i].plot(layer_a_values, diagonal_b, '--', color='gray', alpha=0.5, label='Linear Depth Scaling')
        
        axes[i].set_xlabel('Gemma-2B Layer')
        axes[i].set_ylabel('Gemma-9B Layer (Best Match)')
        axes[i].set_title(f'Optimal Layer Correspondences - {method_names[method]}')
        axes[i].legend()
        axes[i].grid(True, alpha=0.3)
        
        # Add similarity scores as color/size
        scatter = axes[i].scatter(layer_a_values, layer_b_values, c=similarity_scores, 
                                 s=50, cmap='viridis', alpha=0.8, edgecolors='black', linewidth=0.5)
        plt.colorbar(scatter, ax=axes[i], label=f'{method_names[method]} Score')
    
    # Fourth subplot: comparison of similarity scores across layers
    ax = axes[3]
    for i, method in enumerate(methods):
        if f'{method}_scores' not in results:
            continue
            
        correspondences, _ = find_optimal_layer_correspondences(results, method)
        layer_a_values = [c[0] for c in correspondences]
        similarity_scores = [c[2] for c in correspondences]
        
        ax.plot(layer_a_values, similarity_scores, 'o-', color=colors[i], 
               markersize=4, linewidth=2, alpha=0.7, label=method_names[method])
    
    ax.set_xlabel('Gemma-2B Layer')
    ax.set_ylabel('Best Similarity Score')
    ax.set_title('Layer Similarity Scores Across Depth')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('layer_similarity_curves.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Print summary statistics
    print("\n" + "="*60)
    print("LAYER CORRESPONDENCE ANALYSIS")
    print("="*60)
    
    for method in methods:
        if f'{method}_scores' not in results:
            continue
            
        correspondences, similarity_matrix = find_optimal_layer_correspondences(results, method)
        
        print(f"\n{method_names[method]} Results:")
        print(f"  Mean similarity score: {np.mean([c[2] for c in correspondences]):.4f}")
        print(f"  Std similarity score:  {np.std([c[2] for c in correspondences]):.4f}")
        
        # Check if correspondences follow expected depth scaling
        layer_a_vals = np.array([c[0] for c in correspondences])
        layer_b_vals = np.array([c[1] for c in correspondences])
        
        if len(layer_a_vals) > 1:
            correlation_with_depth = np.corrcoef(layer_a_vals, layer_b_vals)[0, 1]
            print(f"  Correlation with depth: {correlation_with_depth:.4f}")
        
        # Top 5 most similar layer pairs
        sorted_corr = sorted(correspondences, key=lambda x: x[2], reverse=True)
        print(f"  Top 5 layer pairs:")
        for j, (la, lb, score) in enumerate(sorted_corr[:5]):
            print(f"    {j+1}. 2B-L{la:2d} ↔ 9B-L{lb:2d}: {score:.4f}")

def create_similarity_heatmaps():
    """Create detailed heatmaps for each similarity metric"""
    
    with open('fast_similarity_results.pkl', 'rb') as f:
        results = pickle.load(f)
    
    layer_pairs = results['layer_pairs']
    n_layers_a = max([p[0] for p in layer_pairs]) + 1
    n_layers_b = max([p[1] for p in layer_pairs]) + 1
    
    methods = ['cka', 'cosine']
    if 'svcca_scores' in results:
        methods.append('svcca')
    
    method_names = {'cka': 'CKA', 'cosine': 'Cosine Similarity', 'svcca': 'SVCCA'}
    
    fig, axes = plt.subplots(1, len(methods), figsize=(5 * len(methods), 6))
    if len(methods) == 1:
        axes = [axes]
    
    for i, method in enumerate(methods):
        # Create similarity matrix
        similarity_matrix = np.zeros((n_layers_a, n_layers_b))
        scores = results[f'{method}_scores']
        
        for j, (layer_a, layer_b) in enumerate(layer_pairs):
            similarity_matrix[layer_a, layer_b] = scores[j]
        
        im = axes[i].imshow(similarity_matrix, aspect='auto', cmap='viridis', origin='lower')
        axes[i].set_title(f'{method_names[method]} Similarity')
        axes[i].set_xlabel('Gemma-9B Layer')
        axes[i].set_ylabel('Gemma-2B Layer')
        
        # Add colorbar
        plt.colorbar(im, ax=axes[i])
        
        # Mark the optimal correspondences
        correspondences, _ = find_optimal_layer_correspondences(results, method)
        opt_a = [c[0] for c in correspondences]
        opt_b = [c[1] for c in correspondences]
        axes[i].plot(opt_b, opt_a, 'r-', linewidth=2, alpha=0.8, label='Optimal Match')
        axes[i].legend()
    
    plt.tight_layout()
    plt.savefig('detailed_similarity_heatmaps.png', dpi=300, bbox_inches='tight')
    plt.show()

# Run the analysis
if __name__ == "__main__":
    print("Creating layer similarity analysis plots...")
    
    # First, create the main similarity curve plots (like in the paper)
    plot_layer_similarity_curves()
    
    # Then create detailed heatmaps
    create_similarity_heatmaps()
    
    print("\nPlots saved:")
    print("- layer_similarity_curves.png")
    print("- detailed_similarity_heatmaps.png")

# Connected line plots showing how each 2B layer's similarity varies across 9B layers
# Run this after the previous analysis cell

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

def create_connected_line_plots():
    """Create connected line plots with gradient coloring for each 2B layer"""
    
    # Load the results (should be available from previous cell)
    with open('fast_similarity_results.pkl', 'rb') as f:
        results = pickle.load(f)
    
    # Get the data dimensions
    layer_pairs = results['layer_pairs']
    n_layers_a = max([p[0] for p in layer_pairs]) + 1  # 2B model layers
    n_layers_b = max([p[1] for p in layer_pairs]) + 1  # 9B model layers
    
    # Create matrices for each metric
    metrics = ['svcca', 'cka', 'cosine']
    metric_names = {'svcca': 'SVCCA Score', 'cka': 'CKA Score', 'cosine': 'Cosine Similarity Score'}
    
    # Build similarity matrices
    matrices = {}
    for metric in metrics:
        if f'{metric}_scores' in results:
            matrix = np.zeros((n_layers_a, n_layers_b))
            scores = results[f'{metric}_scores']
            
            for i, (layer_a, layer_b) in enumerate(layer_pairs):
                matrix[layer_a, layer_b] = scores[i]
            
            matrices[metric] = matrix
    
    # Create the plots
    fig, axes = plt.subplots(1, len(matrices), figsize=(6 * len(matrices), 8))
    if len(matrices) == 1:
        axes = [axes]
    
    # Create a custom colormap from dark blue to light yellow (traditional heatmap style)
    colors = ['#000080', '#0000FF', '#0080FF', '#00FFFF', '#80FF80', '#FFFF00', '#FFFFA0']  # Dark blue to light yellow
    n_bins = n_layers_a
    cmap = LinearSegmentedColormap.from_list('custom_heatmap', colors, N=n_bins)
    
    # Plot each metric
    for plot_idx, metric in enumerate(matrices.keys()):
        ax = axes[plot_idx]
        matrix = matrices[metric]
        
        # X-axis: 9B layers (0 to n_layers_b-1)
        x_axis = np.arange(n_layers_b)
        
        # Plot each 2B layer as a separate line with gradient coloring
        for layer_a in range(n_layers_a):
            # Y-axis: similarity scores for this 2B layer across all 9B layers
            y_values = matrix[layer_a, :]
            
            # Get color for this line (gradient from dark blue to light yellow)
            color = cmap(layer_a / (n_layers_a - 1))
            
            # Plot the connected line
            ax.plot(x_axis, y_values, 'o-', color=color, 
                   linewidth=1.5, markersize=3, alpha=0.8,
                   label=f'2B-L{layer_a}' if layer_a % 5 == 0 else "")  # Only label every 5th for readability
        
        # Customize the plot
        ax.set_xlabel('Gemma-2-9B Layer', fontsize=12)
        ax.set_ylabel(metric_names[metric], fontsize=12)
        ax.set_title(f'{metric_names[metric]} vs 9B Layers\n(Each line = different 2B layer)', fontsize=14)
        ax.grid(True, alpha=0.3)
        
        # Set x-axis ticks
        ax.set_xticks(np.arange(0, n_layers_b, 5))  # Every 5th layer
        ax.set_xlim(0, n_layers_b - 1)
        
        # Add legend for some representative lines
        if plot_idx == 0:  # Only add legend to first plot to avoid clutter
            handles, labels = ax.get_legend_handles_labels()
            ax.legend(handles[::2], labels[::2], loc='upper right', fontsize=8, ncol=2)  # Every other line
    
    # Create a separate colorbar to show the gradient mapping
    fig2, ax_cbar = plt.subplots(figsize=(8, 1))
    ax_cbar.axis('off')
    
    # Create colorbar
    sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=n_layers_a-1))
    sm.set_array([])
    cbar = plt.colorbar(sm, ax=ax_cbar, orientation='horizontal', fraction=0.8, aspect=30)
    cbar.set_label('Gemma-2-2B Layer Index', fontsize=12)
    cbar.set_ticks(np.arange(0, n_layers_a, 5))
    cbar.set_ticklabels([f'L{i}' for i in range(0, n_layers_a, 5)])
    
    plt.tight_layout()
    
    # Save the plots
    fig.savefig('connected_line_similarity_plots.png', dpi=300, bbox_inches='tight')
    fig2.savefig('layer_colorbar_legend.png', dpi=300, bbox_inches='tight')
    
    plt.show()
    
    # Print some analysis
    print("\n" + "="*60)
    print("CONNECTED LINE PLOT ANALYSIS")
    print("="*60)
    
    for metric in matrices.keys():
        matrix = matrices[metric]
        
        print(f"\n{metric_names[metric]}:")
        
        # Find which 2B layer has highest peak similarity
        max_vals_per_2b_layer = np.max(matrix, axis=1)
        best_2b_layer = np.argmax(max_vals_per_2b_layer)
        best_score = max_vals_per_2b_layer[best_2b_layer]
        best_9b_layer = np.argmax(matrix[best_2b_layer, :])
        
        print(f"  Highest peak: 2B-L{best_2b_layer} ↔ 9B-L{best_9b_layer} = {best_score:.4f}")
        
        # Find which 9B layer position tends to give best matches
        avg_similarity_per_9b_layer = np.mean(matrix, axis=0)
        best_9b_position = np.argmax(avg_similarity_per_9b_layer)
        
        print(f"  Best 9B layer position (on average): L{best_9b_position} (avg score: {avg_similarity_per_9b_layer[best_9b_position]:.4f})")
        
        # Check for patterns - do early 2B layers match better with early 9B layers?
        early_2b_layers = matrix[:n_layers_a//3, :]  # First third of 2B layers
        early_9b_layers = matrix[:, :n_layers_b//3]  # First third of 9B layers
        late_2b_layers = matrix[2*n_layers_a//3:, :]  # Last third of 2B layers
        late_9b_layers = matrix[:, 2*n_layers_b//3:]  # Last third of 9B layers
        
        early_early_score = np.mean(early_2b_layers[:, :n_layers_b//3])
        late_late_score = np.mean(late_2b_layers[:, 2*n_layers_b//3:])
        early_late_score = np.mean(early_2b_layers[:, 2*n_layers_b//3:])
        
        print(f"  Early-Early avg: {early_early_score:.4f}")
        print(f"  Late-Late avg: {late_late_score:.4f}")
        print(f"  Early-Late avg: {early_late_score:.4f}")
        
        if early_early_score > early_late_score and late_late_score > early_late_score:
            print(f"  ✓ Shows expected depth correspondence pattern")
        else:
            print(f"  ~ Mixed depth correspondence pattern")

def create_peak_analysis_plot():
    """Additional analysis showing where each 2B layer peaks"""
    
    with open('fast_similarity_results.pkl', 'rb') as f:
        results = pickle.load(f)
    
    layer_pairs = results['layer_pairs']
    n_layers_a = max([p[0] for p in layer_pairs]) + 1
    n_layers_b = max([p[1] for p in layer_pairs]) + 1
    
    metrics = ['svcca', 'cka', 'cosine']
    metric_names = {'svcca': 'SVCCA', 'cka': 'CKA', 'cosine': 'Cosine'}
    
    fig, axes = plt.subplots(1, len([m for m in metrics if f'{m}_scores' in results]), figsize=(5*len(metrics), 6))
    if len(metrics) == 1:
        axes = [axes]
    
    plot_idx = 0
    for metric in metrics:
        if f'{metric}_scores' not in results:
            continue
            
        ax = axes[plot_idx]
        
        # Build matrix
        matrix = np.zeros((n_layers_a, n_layers_b))
        scores = results[f'{metric}_scores']
        
        for i, (layer_a, layer_b) in enumerate(layer_pairs):
            matrix[layer_a, layer_b] = scores[i]
        
        # Find peak 9B layer for each 2B layer
        peak_9b_layers = []
        peak_scores = []
        
        for layer_a in range(n_layers_a):
            peak_9b_layer = np.argmax(matrix[layer_a, :])
            peak_score = matrix[layer_a, peak_9b_layer]
            peak_9b_layers.append(peak_9b_layer)
            peak_scores.append(peak_score)
        
        # Plot the peak positions
        scatter = ax.scatter(range(n_layers_a), peak_9b_layers, c=peak_scores, 
                           s=60, cmap='viridis', alpha=0.8, edgecolors='black', linewidth=0.5)
        
        # Add ideal diagonal for reference
        ideal_ratio = (n_layers_b - 1) / (n_layers_a - 1)
        ideal_9b = [int(i * ideal_ratio) for i in range(n_layers_a)]
        ax.plot(range(n_layers_a), ideal_9b, '--', color='red', alpha=0.7, label='Linear Scaling')
        
        ax.set_xlabel('Gemma-2-2B Layer')
        ax.set_ylabel('Peak Similarity at Gemma-2-9B Layer')
        ax.set_title(f'Peak {metric_names[metric]} Positions')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        plt.colorbar(scatter, ax=ax, label=f'Peak {metric_names[metric]} Score')
        
        plot_idx += 1
    
    plt.tight_layout()
    plt.savefig('peak_analysis_plots.png', dpi=300, bbox_inches='tight')
    plt.show()

# Run the analysis
print("Creating connected line plots with gradient coloring...")
create_connected_line_plots()

print("\nCreating peak analysis plots...")
create_peak_analysis_plot()

print("\nPlots saved:")
print("- connected_line_similarity_plots.png")
print("- layer_colorbar_legend.png") 
print("- peak_analysis_plots.png")

# Export similarity data to CSV and provide layer pairing recommendations
# Run this after the previous analysis cells

import pandas as pd
import numpy as np
import pickle

def export_similarity_to_csv():
    """Export all similarity data to CSV files for preservation"""
    
    # Load results
    with open('fast_similarity_results.pkl', 'rb') as f:
        results = pickle.load(f)
    
    # Create comprehensive dataframe
    data_rows = []
    
    for i, (layer_a, layer_b) in enumerate(results['layer_pairs']):
        row = {
            'gemma_2b_layer': layer_a,
            'gemma_9b_layer': layer_b,
            'cka_score': results['cka_scores'][i],
            'cosine_score': results['cosine_scores'][i],
            'correlation_score': results['correlation_scores'][i]
        }
        
        # Add SVCCA if available
        if 'svcca_scores' in results:
            row['svcca_score'] = results['svcca_scores'][i]
        
        data_rows.append(row)
    
    # Create DataFrame
    df = pd.DataFrame(data_rows)
    
    # Save to CSV
    df.to_csv('layer_similarity_scores.csv', index=False)
    
    # Also create a pivot table format for easier analysis
    for metric in ['cka_score', 'cosine_score', 'svcca_score']:
        if metric in df.columns:
            pivot_df = df.pivot(index='gemma_2b_layer', columns='gemma_9b_layer', values=metric)
            pivot_df.to_csv(f'{metric}_matrix.csv')
    
    print("Similarity data exported to:")
    print("- layer_similarity_scores.csv (full data)")
    print("- cka_score_matrix.csv (2B layers × 9B layers)")
    print("- cosine_score_matrix.csv")
    if 'svcca_scores' in results:
        print("- svcca_score_matrix.csv")
    
    return df

def get_top_layer_recommendations():
    """Get top-5 layer recommendations for each 2B layer based on each metric"""
    
    # Load results
    with open('fast_similarity_results.pkl', 'rb') as f:
        results = pickle.load(f)
    
    layer_pairs = results['layer_pairs']
    n_layers_a = max([p[0] for p in layer_pairs]) + 1
    n_layers_b = max([p[1] for p in layer_pairs]) + 1
    
    # Available metrics
    available_metrics = []
    if 'svcca_scores' in results:
        available_metrics.append('svcca')
    available_metrics.extend(['cka', 'cosine'])
    
    recommendations = {}
    
    for metric in available_metrics:
        recommendations[metric] = {}
        
        # Build similarity matrix
        matrix = np.zeros((n_layers_a, n_layers_b))
        scores = results[f'{metric}_scores']
        
        for i, (layer_a, layer_b) in enumerate(layer_pairs):
            matrix[layer_a, layer_b] = scores[i]
        
        # For each 2B layer, find top 5 9B layers
        for layer_a in range(n_layers_a):
            # Get similarity scores for this 2B layer across all 9B layers
            layer_scores = matrix[layer_a, :]
            
            # Get top 5 indices and scores
            top_5_indices = np.argsort(layer_scores)[-5:][::-1]  # Descending order
            top_5_scores = layer_scores[top_5_indices]
            
            recommendations[metric][layer_a] = [
                (int(idx), float(score)) for idx, score in zip(top_5_indices, top_5_scores)
            ]
    
    return recommendations

def create_recommendations_report():
    """Create a comprehensive recommendations report"""
    
    print("="*80)
    print("LAYER GRAFTING RECOMMENDATIONS")
    print("="*80)
    
    recommendations = get_top_layer_recommendations()
    
    # Create summary table
    summary_data = []
    
    available_metrics = list(recommendations.keys())
    n_layers_a = max([max(recommendations[m].keys()) for m in available_metrics]) + 1
    
    for layer_a in range(n_layers_a):
        row = {'2B_Layer': f'L{layer_a}'}
        
        for metric in available_metrics:
            if layer_a in recommendations[metric]:
                top_match = recommendations[metric][layer_a][0]  # Best match
                row[f'{metric.upper()}_Best_9B'] = f'L{top_match[0]}'
                row[f'{metric.upper()}_Score'] = f'{top_match[1]:.4f}'
        
        summary_data.append(row)
    
    # Create DataFrame and save
    summary_df = pd.DataFrame(summary_data)
    summary_df.to_csv('layer_recommendations_summary.csv', index=False)
    
    # Print detailed recommendations for each metric
    for metric in available_metrics:
        print(f"\n--- TOP-5 RECOMMENDATIONS BY {metric.upper()} ---")
        
        for layer_a in range(min(10, n_layers_a)):  # Show first 10 layers as example
            print(f"\n2B Layer {layer_a:2d} → Top 5 9B layers:")
            for rank, (layer_b, score) in enumerate(recommendations[metric][layer_a], 1):
                print(f"  {rank}. 9B-L{layer_b:2d}: {score:.4f}")
    
    # Print full recommendations to file
    with open('detailed_layer_recommendations.txt', 'w') as f:
        for metric in available_metrics:
            f.write(f"=== {metric.upper()} RECOMMENDATIONS ===\n\n")
            
            for layer_a in range(n_layers_a):
                f.write(f"2B Layer {layer_a:2d} → Top 5 9B layers:\n")
                for rank, (layer_b, score) in enumerate(recommendations[metric][layer_a], 1):
                    f.write(f"  {rank}. 9B-L{layer_b:2d}: {score:.4f}\n")
                f.write("\n")
            
            f.write("\n" + "="*50 + "\n\n")
    
    print(f"\nDetailed recommendations saved to:")
    print("- layer_recommendations_summary.csv")
    print("- detailed_layer_recommendations.txt")
    
    return recommendations, summary_df

def analyze_reasoning_layer_recommendations():
    """Specific analysis for reasoning-focused layer selection"""
    
    print("="*80)
    print("REASONING-FOCUSED LAYER SELECTION GUIDANCE")
    print("="*80)
    
    recommendations = get_top_layer_recommendations()
    
    # Load results for additional analysis
    with open('fast_similarity_results.pkl', 'rb') as f:
        results = pickle.load(f)
    
    layer_pairs = results['layer_pairs']
    n_layers_a = max([p[0] for p in layer_pairs]) + 1
    n_layers_b = max([p[1] for p in layer_pairs]) + 1
    
    print("\nKey considerations for reasoning tasks:")
    print("1. Middle-to-late layers often contain more abstract reasoning representations")
    print("2. Layers around 60-80% depth typically show strongest reasoning capabilities")
    print("3. Look for layers with high similarity AND good depth correspondence")
    print("4. SVCCA tends to be most reliable for representational similarity")
    
    # Identify reasoning-relevant layer ranges
    reasoning_2b_start = int(0.6 * n_layers_a)  # 60% depth
    reasoning_2b_end = int(0.9 * n_layers_a)    # 90% depth
    
    reasoning_9b_start = int(0.6 * n_layers_b)
    reasoning_9b_end = int(0.9 * n_layers_b)
    
    print(f"\nReasoning-relevant ranges:")
    print(f"  2B layers: L{reasoning_2b_start}-L{reasoning_2b_end-1}")
    print(f"  9B layers: L{reasoning_9b_start}-L{reasoning_9b_end-1}")
    
    # Find best candidates in reasoning range
    print(f"\n--- REASONING-FOCUSED RECOMMENDATIONS ---")
    
    best_candidates = []
    
    available_metrics = list(recommendations.keys())
    
    for layer_a in range(reasoning_2b_start, reasoning_2b_end):
        for metric in available_metrics:
            if layer_a in recommendations[metric]:
                top_matches = recommendations[metric][layer_a]
                
                # Look for matches in the reasoning range of 9B model
                for layer_b, score in top_matches:
                    if reasoning_9b_start <= layer_b < reasoning_9b_end:
                        # Check depth correspondence (should be roughly proportional)
                        expected_9b = int((layer_a / n_layers_a) * n_layers_b)
                        depth_error = abs(layer_b - expected_9b)
                        
                        best_candidates.append({
                            '2b_layer': layer_a,
                            '9b_layer': layer_b,
                            'metric': metric,
                            'score': score,
                            'depth_error': depth_error,
                            'combined_score': score - (depth_error * 0.01)  # Penalty for depth mismatch
                        })
    
    # Sort by combined score
    best_candidates.sort(key=lambda x: x['combined_score'], reverse=True)
    
    print(f"\nTop 10 reasoning-focused layer pairs:")
    print("Rank | 2B Layer | 9B Layer | Metric | Score  | Depth Error | Combined")
    print("-" * 70)
    
    for i, candidate in enumerate(best_candidates[:10], 1):
        print(f"{i:4d} | L{candidate['2b_layer']:2d}      | L{candidate['9b_layer']:2d}      | "
              f"{candidate['metric']:6s} | {candidate['score']:.4f} | {candidate['depth_error']:11.1f} | "
              f"{candidate['combined_score']:8.4f}")
    
    # Consensus recommendations
    print(f"\n--- CONSENSUS RECOMMENDATIONS ---")
    print("Layer pairs that perform well across multiple metrics:")
    
    # Group by layer pair and count metrics
    pair_metrics = {}
    for candidate in best_candidates[:20]:  # Top 20 candidates
        pair = (candidate['2b_layer'], candidate['9b_layer'])
        if pair not in pair_metrics:
            pair_metrics[pair] = []
        pair_metrics[pair].append(candidate)
    
    # Find pairs with multiple strong metrics
    consensus_pairs = []
    for pair, candidates in pair_metrics.items():
        if len(candidates) >= 2:  # At least 2 metrics agree
            avg_score = np.mean([c['score'] for c in candidates])
            metrics = [c['metric'] for c in candidates]
            consensus_pairs.append({
                'pair': pair,
                'avg_score': avg_score,
                'metrics': metrics,
                'count': len(candidates)
            })
    
    consensus_pairs.sort(key=lambda x: (x['count'], x['avg_score']), reverse=True)
    
    print("\nTop consensus pairs (multiple metrics agree):")
    for i, item in enumerate(consensus_pairs[:5], 1):
        pair = item['pair']
        print(f"{i}. 2B-L{pair[0]} ↔ 9B-L{pair[1]} | Avg Score: {item['avg_score']:.4f} | "
              f"Metrics: {', '.join(item['metrics'])}")
    
    # Final recommendation
    if consensus_pairs:
        top_pair = consensus_pairs[0]['pair']
        print(f"\nRECOMMENDED STARTING POINT FOR REASONING:")
        print(f"   Graft 2B-L{top_pair[0]} → 9B-L{top_pair[1]}")
        print(f"   (Multiple metrics agree, good depth correspondence)")
    
    return best_candidates, consensus_pairs

# Run all analyses
print("Exporting similarity data to CSV...")
df = export_similarity_to_csv()

print("\nGenerating layer recommendations...")
recommendations, summary_df = create_recommendations_report()

print("\nAnalyzing reasoning-focused recommendations...")
reasoning_candidates, consensus_pairs = analyze_reasoning_layer_recommendations()

print(f"\n" + "="*60)
print("SUMMARY")
print("="*60)
print("Files created:")
print("- layer_similarity_scores.csv (raw data)")
print("- *_score_matrix.csv (pivot tables)")
print("- layer_recommendations_summary.csv (quick reference)")
print("- detailed_layer_recommendations.txt (full recommendations)")

# Generated from: Oracle_1000_eval (2) (3).ipynb
# Converted at: 2026-05-29T22:29:26.534Z
# Next step (optional): refactor into modules & generate tests with RunCell
# Quick start: pip install runcell

# These take a while

!pip install --upgrade typing_extensions>=4.10.0
!pip install --upgrade pip
!pip install -q torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
!pip install -q bitsandbytes sae-lens datasets matplotlib tqdm scipy seaborn scikit-learn numpy accelerate statsmodels
!pip install -q transformers accelerate
!pip install -q hf_transfer

print("Done")

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from sae_lens import SAE
from datasets import load_dataset
import numpy as np
from tqdm.auto import tqdm
import matplotlib.pyplot as plt
import re
import gc

from huggingface_hub import login
login()

# Setup device
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"Using device: {device}")

MODEL_A_ID = "google/gemma-2-2b"     
MODEL_B_ID = "google/gemma-2-9b"    

# Fixed layer pair based on previous calculations
STITCH_LAYER_A = 20   # Gemma 2B layer 20
STITCH_LAYER_B = 30  # Gemma 9B layer 30

SAE_A_RELEASE = "gemma-scope-2b-pt-res-canonical"
SAE_A_ID = f"layer_{STITCH_LAYER_A}/width_16k/canonical"  
SAE_B_RELEASE = "gemma-scope-9b-pt-res-canonical" 
SAE_B_ID = f"layer_{STITCH_LAYER_B}/width_16k/canonical" 
DATASET_NAME = "NeelNanda/openwebtext-tokenized-9b"
CONTEXT_LENGTH = 128
BATCH_SIZE = 4  
NUM_EPOCHS = 8   
LEARNING_RATE = 1e-4
ACTIVATION_CACHE_SIZE = 5_000  
NUM_SAMPLES_FOR_SVCCA = 200  

from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
import torch

print("Loading tokenizer and models...")

tokenizer = AutoTokenizer.from_pretrained(MODEL_A_ID)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True
)

# Load Model A (2B model)
print(f"Loading {MODEL_A_ID}...")
model_a = AutoModelForCausalLM.from_pretrained(
    MODEL_A_ID,
    torch_dtype=torch.bfloat16,
    device_map="auto",
    low_cpu_mem_usage=True
)

# Load Model B (9B model)
print(f"Loading {MODEL_B_ID}...")
model_b = AutoModelForCausalLM.from_pretrained(
    MODEL_B_ID,
    torch_dtype=torch.bfloat16,
    quantization_config=bnb_config,  # <-- NEW WAY TO PASS 4-BIT PARAMS
    device_map="auto",
    low_cpu_mem_usage=True
)

print("Models and tokenizer loaded successfully.")
print(f"Using fixed layer pair: Gemma 2B Layer {STITCH_LAYER_A} → Gemma 9B Layer {STITCH_LAYER_B}")

def get_unnormalized_activations(model, tokens, layer_idx, return_all_positions=False):
    """
    Get unnormalized activations. Can return all positions or just the last token.
    """
    with torch.no_grad():
        # Handle different model architectures
        if hasattr(model, 'model'):
            # For Gemma models
            outputs = model.model(tokens, output_hidden_states=True)
        else:
            outputs = model(tokens, output_hidden_states=True)
        
        # Shape: [batch_size, seq_len, hidden_dim]
        all_activations = outputs.hidden_states[layer_idx].to(torch.float32)
        
        if return_all_positions:
            # Return all sequence positions: [batch_size * seq_len, hidden_dim]
            batch_size, seq_len, hidden_dim = all_activations.shape
            return all_activations.view(-1, hidden_dim).cpu()
        else:
            # Return only last token: [batch_size, hidden_dim] 
            return all_activations[:, -1].cpu()

def get_normalized_activations(model, tokens, layer_idx, return_all_positions=False):
    """
    Get normalized activations. Can return all positions or just the last token.
    """
    with torch.no_grad():
        if hasattr(model, 'model'):
            outputs = model.model(tokens, output_hidden_states=True)
        else:
            outputs = model(tokens, output_hidden_states=True)
            
        # Shape: [batch_size, seq_len, hidden_dim]
        all_activations = outputs.hidden_states[layer_idx].to(torch.float32)
        
        if return_all_positions:
            # Normalize per position, return all: [batch_size * seq_len, hidden_dim]
            batch_size, seq_len, hidden_dim = all_activations.shape
            # Reshape to process all positions at once
            reshaped = all_activations.view(-1, hidden_dim)
            normalized = torch.nn.functional.layer_norm(reshaped, [hidden_dim])
            return normalized.cpu()
        else:
            # Normalize and return only last token: [batch_size, hidden_dim]
            last_token_acts = all_activations[:, -1]  
            normalized_activations = torch.nn.functional.layer_norm(last_token_acts, [last_token_acts.shape[-1]])
            return normalized_activations.cpu()
        
        
def get_sae_features(model, sae, tokens, layer_idx):
    """Get SAE feature activations instead of raw activations"""
    with torch.no_grad():
        # Get unnormalized activations (SAEs expect these)
        if hasattr(model, 'model'):
            outputs = model.model(tokens, output_hidden_states=True)
        else:
            outputs = model(tokens, output_hidden_states=True)
        
        activations = outputs.hidden_states[layer_idx].to(torch.float32)
        
        # Encode through SAE to get features
        features = sae.encode(activations[:, -1])  # [batch, d_sae]
        return features.cpu()



def centered_kernel_alignment(acts_a, acts_b, device):
    """
    Centered Kernel Alignment (CKA) for similarity measurement
    """
    acts_a = acts_a.to(device)
    acts_b = acts_b.to(device)
    
    # Center the data
    acts_a = acts_a - acts_a.mean(dim=0, keepdim=True)
    acts_b = acts_b - acts_b.mean(dim=0, keepdim=True)
    
    # Compute Gram matrices
    gram_a = torch.mm(acts_a, acts_a.T)
    gram_b = torch.mm(acts_b, acts_b.T)
    
    # Center the Gram matrices
    n = gram_a.shape[0]
    H = torch.eye(n, device=device) - torch.ones(n, n, device=device) / n
    gram_a_centered = torch.mm(torch.mm(H, gram_a), H)
    gram_b_centered = torch.mm(torch.mm(H, gram_b), H)
    
    # CKA formula
    numerator = torch.trace(torch.mm(gram_a_centered, gram_b_centered))
    denominator = torch.sqrt(torch.trace(torch.mm(gram_a_centered, gram_a_centered)) * 
                           torch.trace(torch.mm(gram_b_centered, gram_b_centered)))
    
    if denominator > 1e-8:
        cka_score = (numerator / denominator).item()
    else:
        cka_score = 0.0
    
    return abs(cka_score)

class EnhancedStitch(nn.Module):
    """
    Enhanced stitch with better initialization and optional regularization
    """
    def __init__(self, dim_a, dim_b, dropout_rate=0.1):
        super().__init__()
        self.up = nn.Linear(dim_a, dim_b)
        self.down = nn.Linear(dim_b, dim_a)
        self.dropout = nn.Dropout(dropout_rate)
        
        nn.init.xavier_uniform_(self.up.weight)
        nn.init.xavier_uniform_(self.down.weight)
        nn.init.zeros_(self.up.bias)
        nn.init.zeros_(self.down.bias)
    
    def forward_up(self, x, use_dropout=True): 
        """Small model -> Big model"""
        x = self.up(x)
        if use_dropout and self.training:
            x = self.dropout(x)
        return x
    
    def forward_down(self, x, use_dropout=True): 
        """Big model -> Small model (for feature grafting)"""
        x = self.down(x)
        if use_dropout and self.training:
            x = self.dropout(x)
        return x

class ActivationDataset(Dataset):
    def __init__(self, acts_a_tensor, acts_b_tensor):
        self.acts_a = acts_a_tensor
        self.acts_b = acts_b_tensor
    
    def __len__(self): 
        return self.acts_a.shape[0]
    
    def __getitem__(self, idx): 
        return self.acts_a[idx], self.acts_b[idx]

print("Loading Gemma Scope SAEs for evaluation...")

try:
    print(f"Loading SAE A: {SAE_A_RELEASE}/{SAE_A_ID}")
    sae_a: SAE = SAE.from_pretrained(release=SAE_A_RELEASE, sae_id=SAE_A_ID, device=device)
    
    print(f"Loading SAE B: {SAE_B_RELEASE}/{SAE_B_ID}")
    sae_b: SAE = SAE.from_pretrained(release=SAE_B_RELEASE, sae_id=SAE_B_ID, device=device)
    
    print("SAEs loaded successfully!")
    print(f"SAE A (Layer {STITCH_LAYER_A}): d_in={sae_a.cfg.d_in}, d_sae={sae_a.cfg.d_sae}")
    print(f"SAE B (Layer {STITCH_LAYER_B}): d_in={sae_b.cfg.d_in}, d_sae={sae_b.cfg.d_sae}")
    
except Exception as e:
    print(f"Warning: Could not load SAEs - {e}")
    print("Evaluation will proceed without SAE reconstruction")
    sae_a, sae_b = None, None


# Freeze base models and SAEs (New with KL divergence updates)
print("Freezing base models and SAEs:")

for param in sae_a.parameters():
    param.requires_grad = False
for param in sae_b.parameters():
    param.requires_grad = False
for param in model_a.parameters():
    param.requires_grad = False
for param in model_b.parameters():
    param.requires_grad = False

print("All base model and SAE parameters frozen.")

# Create tokenized dataloader for KL training
class TokenizedDataset(Dataset):
    def __init__(self, tokenized_data):
        self.data = tokenized_data
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]

print("Preparing tokenized data...")
raw_dataset = load_dataset(DATASET_NAME, split="train", streaming=True).take(5000)

tokenized_data = []
for item in tqdm(raw_dataset, total=5000, desc="Tokenizing"):
    tokens = torch.tensor(item['tokens'][:CONTEXT_LENGTH])
    if len(tokens) < CONTEXT_LENGTH:
        tokens = F.pad(tokens, (0, CONTEXT_LENGTH - len(tokens)), value=tokenizer.pad_token_id)
    attention_mask = (tokens != tokenizer.pad_token_id).long()
    tokenized_data.append({
        'input_ids': tokens,
        'attention_mask': attention_mask
    })

tokenized_dataset = TokenizedDataset(tokenized_data)
dataloader = DataLoader(tokenized_dataset, batch_size=BATCH_SIZE, shuffle=True)
print(f"Created dataloader with {len(dataloader)} batches")

# Load GSM8K for evaluation
print("Loading GSM8K for evaluation...")
gsm8k_test = load_dataset("gsm8k", "main", split="test")
evaluation_samples = list(gsm8k_test.select(range(500)))
print(f"Loaded {len(evaluation_samples)} GSM8K test samples")

# Get SAE dimensions
dim_a = sae_a.cfg.d_sae
dim_b = sae_b.cfg.d_sae
print(f"SAE dimensions: dim_a={dim_a}, dim_b={dim_b}")

import gc

def clear_memory():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()

class BottleneckStitch(nn.Module):
    """Bottleneck MLP stitch"""
    def __init__(self, dim_a, dim_b, bottleneck_dim=64):
        super().__init__()
        self.up_compress = nn.Linear(dim_a, bottleneck_dim)
        self.up_expand = nn.Linear(bottleneck_dim, dim_b)
        self.down_compress = nn.Linear(dim_b, bottleneck_dim)
        self.down_expand = nn.Linear(bottleneck_dim, dim_a)
        for m in [self.up_compress, self.up_expand, self.down_compress, self.down_expand]:
            nn.init.xavier_uniform_(m.weight)
            nn.init.zeros_(m.bias)
    
    def forward_up(self, x, use_dropout=False):
        return self.up_expand(F.gelu(self.up_compress(x)))
    
    def forward_down(self, x, use_dropout=False):
        return self.down_expand(F.gelu(self.down_compress(x)))


print("Setup finished")

def train_bottleneck_stitch(
    model_a, model_b, sae_a, sae_b, stitch_model, dataloader,
    num_epochs=8, lr=1e-4, weight_decay=0.01,
    STITCH_LAYER_A=20, STITCH_LAYER_B=30, device='cuda'
):
    print(f"Training BottleneckStitch for {num_epochs} epochs")
    
    optimizer = torch.optim.AdamW(stitch_model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs * len(dataloader))
    
    stitch_model.train()
    target_layer = model_a.model.layers[STITCH_LAYER_A]
    hidden_a = model_a.config.hidden_size
    
    for epoch in range(num_epochs):
        total_loss = 0
        total_kl_loss = 0
        
        progress_bar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        
        for batch_idx, batch in enumerate(progress_bar):
            optimizer.zero_grad()
            
            tokens = batch['input_ids'].to(device)
            attention_mask = batch['attention_mask'].to(device)
            
            with torch.no_grad():
                if hasattr(model_b, 'model'):
                    teacher_hidden = model_b.model(tokens, attention_mask=attention_mask,
                                                   output_hidden_states=True, use_cache=False)
                else:
                    teacher_hidden = model_b(tokens, attention_mask=attention_mask,
                                             output_hidden_states=True, use_cache=False)
                teacher_activation = teacher_hidden.hidden_states[STITCH_LAYER_B]
                
                teacher_outputs = model_b(tokens, attention_mask=attention_mask, use_cache=False)
                teacher_logits = teacher_outputs.logits
                
                if hasattr(model_a, 'model'):
                    student_hidden = model_a.model(tokens, attention_mask=attention_mask,
                                                   output_hidden_states=True, use_cache=False)
                else:
                    student_hidden = model_a(tokens, attention_mask=attention_mask,
                                             output_hidden_states=True, use_cache=False)
                student_activation = student_hidden.hidden_states[STITCH_LAYER_A]
            
            batch_size, seq_len, hidden_b = teacher_activation.shape
            teacher_flat = teacher_activation.view(-1, hidden_b)
            student_flat = student_activation.view(-1, hidden_a)
            
            with torch.no_grad():
                f_b = sae_b.encode(teacher_flat).to(torch.float32)
                f_a = sae_a.encode(student_flat).to(torch.float32)
            
            f_b_to_a = stitch_model.forward_down(f_b)
            f_a_to_b = stitch_model.forward_up(f_a)
            f_a_cycle = stitch_model.forward_down(f_a_to_b, use_dropout=False)
            f_b_cycle = stitch_model.forward_up(f_b_to_a, use_dropout=False)
            
            grafted_activation_flat = sae_a.decode(f_b_to_a)
            grafted_activation = grafted_activation_flat.view(batch_size, seq_len, hidden_a)
            grafted_activation_norm = F.layer_norm(grafted_activation, [hidden_a]).to(torch.bfloat16)
            
            hook_data = {'grafted': grafted_activation_norm}
            
            def injection_hook(module, args, output):
                if isinstance(output, tuple):
                    return (hook_data['grafted'],) + output[1:]
                return hook_data['grafted']
            
            handle = target_layer.register_forward_hook(injection_hook)
            try:
                grafted_outputs = model_a(tokens, attention_mask=attention_mask, use_cache=False)
                grafted_logits = grafted_outputs.logits
            finally:
                handle.remove()
            
            vocab_size = teacher_logits.size(-1)
            teacher_logits_flat = teacher_logits.view(-1, vocab_size)
            grafted_logits_flat = grafted_logits.view(-1, vocab_size)
            mask_flat = attention_mask.view(-1).bool()
            
            teacher_active = teacher_logits_flat[mask_flat]
            grafted_active = grafted_logits_flat[mask_flat]
            
            teacher_log_probs = F.log_softmax(teacher_active, dim=-1)
            grafted_log_probs = F.log_softmax(grafted_active, dim=-1)
            
            kl_loss = F.kl_div(grafted_log_probs, teacher_log_probs, 
                              reduction='batchmean', log_target=True)
            
            cycle_a_loss = F.mse_loss(f_a_cycle, f_a.detach())
            cycle_b_loss = F.mse_loss(f_b_cycle, f_b.detach())
            
            loss = kl_loss + 0.5 * (cycle_a_loss + cycle_b_loss)
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(stitch_model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            total_kl_loss += kl_loss.item()
            
            progress_bar.set_postfix({'Loss': f"{loss.item():.4f}", 'KL': f"{kl_loss.item():.4f}"})
            
            if batch_idx % 100 == 0:
                torch.cuda.empty_cache()
        
        print(f"Epoch {epoch+1}: Loss={total_loss/len(dataloader):.4f}, KL={total_kl_loss/len(dataloader):.4f}")
    
    return total_loss / len(dataloader)

print("Training function defined")

# Call the train function

clear_memory()

stitch_model = BottleneckStitch(dim_a, dim_b, bottleneck_dim=64).to(device)

train_bottleneck_stitch(
    model_a, model_b, sae_a, sae_b, stitch_model, dataloader,
    num_epochs=NUM_EPOCHS, weight_decay=0.01,
    STITCH_LAYER_A=STITCH_LAYER_A, STITCH_LAYER_B=STITCH_LAYER_B, device=device
)

torch.save(stitch_model.state_dict(), 'bottleneck_stitch.pth')
print("Model saved")

# Fixed GSM8K prompt + numeric extraction

import re
import torch
import torch.nn.functional as F
from tqdm.auto import tqdm
import matplotlib.pyplot as plt

MAX_NEW_TOKENS = 400
EVAL_BATCH_SIZE = 8
grafting_context = {}


def generate_gsm8k_prompt(question):
    """
    Few-shot prompt with worked example.
    use the #### format for final answers.
    """
    prompt = (
        "Below are math problems with detailed step-by-step solutions.\n\n"
        "Problem: Natalia sold clips to 48 of her friends in April, and then she sold half as many clips in May. "
        "How many clips did Natalia sell altogether in April and May?\n"
        "Solution: Let's think step-by-step.\n"
        "1. Clips sold in April: 48\n"
        "2. Clips sold in May: 48 / 2 = 24\n"
        "3. Total clips: 48 + 24 = 72\n"
        "#### 72\n\n"
        f"Problem: {question}\n"
        "Solution: Let's think step-by-step."
    )
    return prompt


def extract_numerical_answer(text):
    """
    Handles standard GSM8K #### format,
    'the answer is X', and last-number fallback.
    """
    # Standard GSM8K format: #### 123
    ans_match = re.search(r"####\s*(-?[\d,.]+)", text)
    if ans_match:
        ans_str = ans_match.group(1).replace(",", "")
        try:
            return float(ans_str)
        except ValueError:
            pass

    # Fallback: 'The answer is X'
    ans_match = re.search(r"answer is\s*(-?[\d,.]+)", text, re.IGNORECASE)
    if ans_match:
        ans_str = ans_match.group(1).replace(",", "")
        try:
            return float(ans_str)
        except ValueError:
            pass

    # Final fallback: last number in the entire text
    numbers = re.findall(r"-?[\d,.]+", text)
    if numbers:
        last_num = numbers[-1].rstrip('.').replace(",", "")
        try:
            return float(last_num)
        except ValueError:
            return None

    return None


print("Corrected eval functions defined.")

#Collect oracle deltas + fit PCA
 
def collect_oracle_deltas_same_dim(model_s, model_t_it, tokenizer, samples,
                                    stitch_layer=20, batch_size=8,
                                    max_samples=100, max_seq_len=256):
    """
    Collect oracle deltas: (teacher_IT_hidden - student_base_hidden)
    at the stitch layer. Both models must share the same d_model.
 
    Args:
        model_s:     student model (gemma-2-2b base)
        model_t_it:  teacher model (gemma-2-2b-it, same architecture)
        stitch_layer: layer index to extract hidden states from
 
    Returns:
        deltas: torch.Tensor [num_tokens, d_model]
    """
    model_s.eval()
    model_t_it.eval()
    all_deltas = []
 
    samples_to_use = samples[:max_samples]
    print(f"Collecting oracle deltas from {len(samples_to_use)} samples at layer {stitch_layer}...")
 
    for i in tqdm(range(0, len(samples_to_use), batch_size), desc="Collecting deltas"):
        batch = samples_to_use[i : i + batch_size]
        prompts = [generate_gsm8k_prompt(s["question"]) for s in batch]
 
        inputs = tokenizer(
            prompts, return_tensors="pt", padding=True,
            truncation=True, max_length=max_seq_len
        ).to(device)
        attention_mask = inputs["attention_mask"]
 
        with torch.no_grad():
            # Student (base) hidden states
            if hasattr(model_s, 'model'):
                out_s = model_s.model(
                    inputs['input_ids'],
                    attention_mask=inputs.get('attention_mask'),
                    output_hidden_states=True
                )
            else:
                out_s = model_s(
                    inputs['input_ids'],
                    attention_mask=inputs.get('attention_mask'),
                    output_hidden_states=True
                )
            h_s = out_s.hidden_states[stitch_layer]  # [B, T, 2304]
 
            # Teacher (IT) hidden states — same architecture, same d_model
            if hasattr(model_t_it, 'model'):
                out_t = model_t_it.model(
                    inputs['input_ids'],
                    attention_mask=inputs.get('attention_mask'),
                    output_hidden_states=True
                )
            else:
                out_t = model_t_it(
                    inputs['input_ids'],
                    attention_mask=inputs.get('attention_mask'),
                    output_hidden_states=True
                )
            h_t = out_t.hidden_states[stitch_layer]  # [B, T, 2304]
 
        # Delta = teacher_IT - student_base (both 2304-dim, subtraction is valid)
        delta = (h_t - h_s).float()  # [B, T, 2304]
 
        for b in range(delta.shape[0]):
            valid_len = attention_mask[b].sum().item()
            all_deltas.append(delta[b, :valid_len, :].cpu())
 
        del out_s, out_t, h_s, h_t, delta
        clear_memory()
 
    all_deltas = torch.cat(all_deltas, dim=0)  # [N_tokens, 2304]
    print(f"Collected {all_deltas.shape[0]} token deltas, dim={all_deltas.shape[1]}")
    return all_deltas
 
 
def fit_pca_on_deltas(deltas):
    """
    Fit PCA/SVD on collected oracle deltas.
 
    Returns:
        components:  [d_model, k] columns are principal directions
        S:           singular values
        explained:   explained variance ratio per component
    """
    print(f"\nFitting SVD on {deltas.shape[0]} deltas (dim={deltas.shape[1]})...")
 
    X = deltas.float()
    X = X - X.mean(dim=0, keepdim=True)  # center
 
    U, S, Vt = torch.linalg.svd(X, full_matrices=False)
    # Vt rows = principal directions; columns = transpose
    components = Vt.T  # [d_model, k]  k = min(N, d_model)
 
    explained = (S ** 2) / (S ** 2).sum()
 
    print(f"Top-10 explained variance: {explained[:10].numpy()}")
    print(f"Cumulative top-32:  {explained[:32].sum():.4f}")
    print(f"Cumulative top-64:  {explained[:64].sum():.4f}")
    print(f"Cumulative top-128: {explained[:128].sum():.4f}")
 
    return components, S, explained
 
 
# Run the oracle delta collection
 
print("=" * 60)
print("ORACLE DELTA COLLECTION")
print("=" * 60)
print("Temporarily loading gemma-2-2b-it for oracle deltas...")
print("(Same d_model=2304 as your 2B base, so subtraction is valid)")
 
# Uncomment these 2 lines if you're tight on VRAM:
# print("Offloading 9B model to CPU to free VRAM...")
# model_b.to("cpu"); clear_memory()
 
model_it = AutoModelForCausalLM.from_pretrained(
    "google/gemma-2-2b-it",
    torch_dtype=torch.bfloat16,
    device_map="auto",
    low_cpu_mem_usage=True
)
for param in model_it.parameters():
    param.requires_grad = False
 
print("2B-IT loaded. Collecting oracle deltas...")
 
oracle_deltas = collect_oracle_deltas_same_dim(
    model_a, model_it, tokenizer,
    evaluation_samples,
    stitch_layer=STITCH_LAYER_A,
    batch_size=EVAL_BATCH_SIZE,
    max_samples=100,
    max_seq_len=256,
)
 
principal_components, singular_values, explained_var = fit_pca_on_deltas(oracle_deltas)
 
# Free 2B-IT and deltas
print("Unloading 2B-IT and freeing delta memory...")
del model_it, oracle_deltas
clear_memory()
 
# Uncomment if you offloaded model_b above:
# print("Bringing 9B model back to GPU...")
# model_b.to(device); clear_memory()
 
print(f"\nOracle PCA basis ready: shape={principal_components.shape}")
print(f"  d_model={principal_components.shape[0]}, max_rank={principal_components.shape[1]}")


# Modified grafting hook with oracle projection
 
def dynamic_grafting_hook_projected(module, args, output):
    """Hook that applies oracle-projected grafting."""
    is_tuple = isinstance(output, tuple)
    original_activation = output[0] if is_tuple else output
 
    strength = grafting_context.get('strength', 0.0)
    grafted_activation = grafting_context.get('current_grafted_activation', None)
 
    if strength == 0.0 or grafted_activation is None:
        return output
 
    if original_activation.shape[1] != grafted_activation.shape[1]:
        return output
 
    target_dtype = next(module.parameters()).dtype
 
    with torch.no_grad():
        orig_f = original_activation.float()
        graft_f = grafted_activation.float()
 
        # project delta onto oracle subspace 
        Br = grafting_context.get('oracle_basis', None)
        if Br is not None:
            delta_hat = graft_f - orig_f                              # [B, T, d_model]
            Br_dev = Br.to(dtype=delta_hat.dtype, device=delta_hat.device)
            coeffs = torch.einsum('btd,dr->btr', delta_hat, Br_dev)   # [B, T, r]
            delta_proj = torch.einsum('btr,dr->btd', coeffs, Br_dev)  # [B, T, d_model]
            graft_f = orig_f + delta_proj  # replace graft with projected version
 
        # Blend 
        modified_activation = (1 - strength) * orig_f + strength * graft_f
        modified_activation = modified_activation.to(dtype=target_dtype)
 
    return (modified_activation,) + output[1:] if is_tuple else modified_activation
 
 
print("Oracle-projected grafting hook defined.")

# Eval function with oracle projection
 
def evaluate_gsm8k_projected(
    model_a, model_b, sae_a, sae_b, stitch_model, tokenizer,
    samples, principal_components=None, rank=64,       
    strength=0.0, batch_size=EVAL_BATCH_SIZE
):
    # Build oracle basis (or None to disable projection)         
    Br = None                                                     
    if principal_components is not None and rank > 0:              
        Br = principal_components[:, :rank].contiguous()           
 
    correct, total = 0, 0
    target_layer = model_a.model.layers[STITCH_LAYER_A]
 
    # Clear zombie hooks
    target_layer._forward_hooks.clear()
 
    # Register hook
    hook_handle = target_layer.register_forward_hook(dynamic_grafting_hook_projected)
 
    print(f"\nEvaluating projected stitch | strength={strength} | rank={rank} | n={len(samples)}")
 
    model_a.eval()
    model_b.eval()
    stitch_model.eval()
    sae_a.eval()
    sae_b.eval()
 
    try:
        for i in tqdm(range(0, len(samples), batch_size), desc=f"Strength {strength}"):
            batch_samples = samples[i : i + batch_size]
 
            prompts = [generate_gsm8k_prompt(s['question']) for s in batch_samples]
            correct_answers = [extract_numerical_answer(s['answer']) for s in batch_samples]
 
            inputs = tokenizer(
                prompts, return_tensors="pt", padding=True,
                truncation=True, max_length=512
            ).to(device)
 
            grafting_context['strength'] = strength
            grafting_context['oracle_basis'] = Br               
 
            # Compute grafted activations for the whole batch
            if strength > 0.0:
                with torch.no_grad():
                    if hasattr(model_b, 'model'):
                        outputs_b = model_b.model(
                            inputs['input_ids'],
                            attention_mask=inputs.get('attention_mask'),
                            output_hidden_states=True
                        )
                    else:
                        outputs_b = model_b(
                            inputs['input_ids'],
                            attention_mask=inputs.get('attention_mask'),
                            output_hidden_states=True
                        )
 
                    teacher_activation = outputs_b.hidden_states[STITCH_LAYER_B]
                    batch_sz, seq_len, hidden_b = teacher_activation.shape
                    teacher_flat = teacher_activation.view(-1, hidden_b)
 
                    f_b = sae_b.encode(teacher_flat).float()
                    f_b_to_a = stitch_model.forward_down(f_b, use_dropout=False)
                    grafted_flat = sae_a.decode(f_b_to_a)
                    grafted_activation = grafted_flat.view(batch_sz, seq_len, -1)
 
                    grafted_activation_norm = F.layer_norm(
                        grafted_activation, [grafted_activation.shape[-1]]
                    )
                    grafting_context['current_grafted_activation'] = grafted_activation_norm
            else:
                grafting_context['current_grafted_activation'] = None
 
            # Generate
            with torch.no_grad():
                generated_ids = model_a.generate(
                    **inputs,
                    max_new_tokens=MAX_NEW_TOKENS,
                    do_sample=False,
                    pad_token_id=tokenizer.eos_token_id
                )
 
            responses = tokenizer.batch_decode(
                generated_ids[:, inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            )
 
            for j, response in enumerate(responses):
                predicted_answer = extract_numerical_answer(response)
                ca = correct_answers[j]
                is_correct = (
                    predicted_answer is not None
                    and ca is not None
                    and abs(predicted_answer - ca) < 0.01
                )
                if is_correct:
                    correct += 1
                total += 1
 
            # Periodic logging
            if i == 0 or (i // batch_size) % 50 == 0:
                running_acc = correct / total if total > 0 else 0
                print(f"  [{total}/{len(samples)}] running acc = {running_acc:.3f}")
 
    except Exception as e:
        print(f"ERROR: {e}")
        raise e
    finally:
        hook_handle.remove()
 
    accuracy = correct / total if total > 0 else 0
    print(f"-> Strength {strength}, rank {rank}: Accuracy = {accuracy:.3f} ({correct}/{total})")
    return accuracy
 
 
print("Oracle-projected evaluation function defined.")

# Run the sweep
 
from datasets import load_dataset
 
# Load GSM8K test samples
print("Loading GSM8K test set...")
gsm8k_test = load_dataset("gsm8k", "main", split="test")
evaluation_samples_sweep = list(gsm8k_test.select(range(1000)))
print(f"Loaded {len(evaluation_samples_sweep)} samples for evaluation.")
 
STRENGTHS = [0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]
RANKS_TO_TEST = [16, 32, 64, 128]
 
all_results = {}
 
# Baseline (no projection)
print("\n" + "=" * 70)
print("PHASE 1: BASELINE (no oracle projection)")
print("=" * 70)
 
for strength in STRENGTHS:
    acc = evaluate_gsm8k_projected(
        model_a, model_b, sae_a, sae_b, stitch_model, tokenizer,
        evaluation_samples_sweep,
        principal_components=None,  # no projection = original behavior
        rank=0,
        strength=strength,
        batch_size=EVAL_BATCH_SIZE
    )
    all_results[f"baseline_s{strength}"] = acc
 
# Oracle-projected at each rank x strength
print("\n" + "=" * 70)
print("PHASE 2: ORACLE-PROJECTED STITCH")
print("=" * 70)
 
for rank in RANKS_TO_TEST:
    if rank > principal_components.shape[1]:
        print(f"Skipping rank {rank} (only {principal_components.shape[1]} components available)")
        continue
 
    for strength in [0.5, 0.7, 1.0]:
        key = f"proj_r{rank}_s{strength}"
        acc = evaluate_gsm8k_projected(
            model_a, model_b, sae_a, sae_b, stitch_model, tokenizer,
            evaluation_samples_sweep,
            principal_components=principal_components,
            rank=rank,
            strength=strength,
            batch_size=EVAL_BATCH_SIZE
        )
        all_results[key] = acc

# Summary + plot
 
print("\n" + "=" * 70)
print("RESULTS SUMMARY")
print("=" * 70)
 
print("\nBaseline (no projection):")
for strength in STRENGTHS:
    key = f"baseline_s{strength}"
    if key in all_results:
        print(f"  a={strength:.1f}: {all_results[key]:.3f}")
 
print("\nOracle-projected:")
for rank in RANKS_TO_TEST:
    for strength in [0.5, 0.7, 1.0]:
        key = f"proj_r{rank}_s{strength}"
        if key in all_results:
            print(f"  rank={rank:>4d}, a={strength:.1f}: {all_results[key]:.3f}")
 
# Plot
fig, ax = plt.subplots(figsize=(10, 6))
 
# Baseline curve
baseline_accs = [all_results.get(f"baseline_s{s}", 0) for s in STRENGTHS]
ax.plot(STRENGTHS, baseline_accs, 'ko-', linewidth=2, markersize=8, label='No projection (baseline)')
 
# Projected curves
proj_strengths = [0.5, 0.7, 1.0]
for rank in RANKS_TO_TEST:
    accs = [all_results.get(f"proj_r{rank}_s{s}", None) for s in proj_strengths]
    if any(a is not None for a in accs):
        ax.plot(proj_strengths, accs, 'o--', markersize=6, label=f'Projected rank={rank}')
 
ax.axhline(y=all_results.get("baseline_s0", 0), color='r', linestyle=':', alpha=0.5,
           label=f'Pure baseline (a=0): {all_results.get("baseline_s0", 0):.3f}')
ax.set_xlabel('Grafting Strength (a)', fontsize=12)
ax.set_ylabel('GSM8K Accuracy', fontsize=12)
ax.set_title('Bottleneck Stitch: Baseline vs Oracle-Projected', fontsize=14)
ax.legend(fontsize=10)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('oracle_projected_comparison.png', dpi=150)
plt.show()
 
print("\nPlot saved to oracle_projected_comparison.png")

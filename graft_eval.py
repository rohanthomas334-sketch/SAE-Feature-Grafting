"""Oracle-projected SAE feature-grafting eval (runnable refactor of Oracle_1000_eval).

Pipeline (faithful to the original notebook, made into a CLI script):
  1. Load gemma-2-2b (student, bf16) + gemma-2-9b (teacher, 4-bit) + GemmaScope SAEs.
  2. Train a bottleneck stitch (9B SAE features -> 2B SAE features) with
     KL distillation + cycle-consistency MSE.
  3. Build an oracle subspace from (gemma-2-2b-it - gemma-2-2b) deltas (PCA).
  4. Sweep grafting strength x oracle-rank on GSM8K and report accuracy.

The grafting uses HF forward hooks (activation injection), which vLLM cannot do,
so this stays on transformers. Use --lite for a fast smoke test.

Env: requires HF_TOKEN to be set (gated Gemma models).
"""
import argparse
import gc
import json
import os

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from eval_common import (
    MAX_NEW_TOKENS,
    extract_numerical_answer,
    generate_gsm8k_prompt,
    is_correct,
    load_gsm8k,
)

device = "cuda" if torch.cuda.is_available() else "cpu"

# Avoid CPU thread oversubscription (the pod reports hundreds of threads on
# ~16 vCPUs, which makes CPU linalg like SVD thrash). Cap intra-op threads.
torch.set_num_threads(min(16, os.cpu_count() or 8))

MODEL_A_ID = "google/gemma-2-2b"
MODEL_B_ID = "google/gemma-2-9b"
MODEL_IT_ID = "google/gemma-2-2b-it"
STITCH_LAYER_A = 20
STITCH_LAYER_B = 30
SAE_A_RELEASE = "gemma-scope-2b-pt-res-canonical"
SAE_A_ID = f"layer_{STITCH_LAYER_A}/width_16k/canonical"
SAE_B_RELEASE = "gemma-scope-9b-pt-res-canonical"
SAE_B_ID = f"layer_{STITCH_LAYER_B}/width_16k/canonical"
DATASET_NAME = "NeelNanda/openwebtext-tokenized-9b"
CONTEXT_LENGTH = 128

grafting_context = {}


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


class TokenizedDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]


class BottleneckStitch(nn.Module):
    """Bottleneck MLP stitch between the two SAE feature spaces."""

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


def load_models():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    print("Loading tokenizer and models...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_A_ID)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
        bnb_4bit_use_double_quant=True,
    )

    model_a = AutoModelForCausalLM.from_pretrained(
        MODEL_A_ID, torch_dtype=torch.bfloat16, device_map="auto", low_cpu_mem_usage=True,
    )
    model_b = AutoModelForCausalLM.from_pretrained(
        MODEL_B_ID, torch_dtype=torch.bfloat16, quantization_config=bnb_config,
        device_map="auto", low_cpu_mem_usage=True,
    )
    for p in model_a.parameters():
        p.requires_grad = False
    for p in model_b.parameters():
        p.requires_grad = False
    print("Models loaded.")
    return tokenizer, model_a, model_b


def load_saes():
    from sae_lens import SAE

    print("Loading GemmaScope SAEs...")
    sae_a = SAE.from_pretrained(release=SAE_A_RELEASE, sae_id=SAE_A_ID, device=device)
    sae_b = SAE.from_pretrained(release=SAE_B_RELEASE, sae_id=SAE_B_ID, device=device)
    for p in sae_a.parameters():
        p.requires_grad = False
    for p in sae_b.parameters():
        p.requires_grad = False
    print(f"SAE A d_sae={sae_a.cfg.d_sae}  SAE B d_sae={sae_b.cfg.d_sae}")
    return sae_a, sae_b


def build_dataloader(tokenizer, num_samples, batch_size):
    from datasets import load_dataset

    print(f"Streaming {num_samples} OpenWebText samples for stitch training...")
    raw = load_dataset(DATASET_NAME, split="train", streaming=True).take(num_samples)
    data = []
    for item in tqdm(raw, total=num_samples, desc="Tokenizing"):
        tokens = torch.tensor(item["tokens"][:CONTEXT_LENGTH])
        if len(tokens) < CONTEXT_LENGTH:
            tokens = F.pad(tokens, (0, CONTEXT_LENGTH - len(tokens)), value=tokenizer.pad_token_id)
        data.append({"input_ids": tokens,
                     "attention_mask": (tokens != tokenizer.pad_token_id).long()})
    return DataLoader(TokenizedDataset(data), batch_size=batch_size, shuffle=True)


def build_gsm8k_dataloader(tokenizer, num_samples, batch_size):
    """Train the stitch on GSM8K-train math text (question + worked solution)."""
    from datasets import load_dataset

    print(f"Loading GSM8K-train math text for stitch training (up to {num_samples})...")
    ds = load_dataset("openai/gsm8k", "main", split="train")
    n = min(num_samples, len(ds))
    data = []
    for i in tqdm(range(n), desc="Tokenizing GSM8K-train"):
        ex = ds[i]
        text = f"{ex['question']}\n{ex['answer']}"
        enc = tokenizer(text, truncation=True, max_length=CONTEXT_LENGTH,
                        padding="max_length", return_tensors="pt")
        data.append({"input_ids": enc["input_ids"][0],
                     "attention_mask": enc["attention_mask"][0]})
    print(f"Built {len(data)} GSM8K-train training examples")
    return DataLoader(TokenizedDataset(data), batch_size=batch_size, shuffle=True)


def build_gsm8k_answer_dataloader(tokenizer, num_samples, batch_size, max_len=384):
    """Answer-span examples: few-shot prompt + gold solution, with the prompt
    boundary recorded so the graft can be applied to question tokens only and the
    KL loss to solution tokens only."""
    from datasets import load_dataset

    print(f"Loading GSM8K-train answer-span examples (up to {num_samples}, max_len={max_len})...")
    ds = load_dataset("openai/gsm8k", "main", split="train")
    n = min(num_samples, len(ds))
    data = []
    for i in tqdm(range(n), desc="Tokenizing answer-span"):
        ex = ds[i]
        prompt = generate_gsm8k_prompt(ex["question"])
        full = prompt + " " + ex["answer"]
        prompt_len = min(len(tokenizer(prompt)["input_ids"]), max_len)
        enc = tokenizer(full, truncation=True, max_length=max_len,
                        padding="max_length", return_tensors="pt")
        data.append({"input_ids": enc["input_ids"][0],
                     "attention_mask": enc["attention_mask"][0],
                     "prompt_len": prompt_len})
    print(f"Built {len(data)} answer-span examples")
    return DataLoader(TokenizedDataset(data), batch_size=batch_size, shuffle=True)


def train_stitch_answer_span(model_a, model_b, sae_a, sae_b, stitch, dataloader, num_epochs, lr):
    """KD where the graft is injected ONLY on prompt/question tokens and the KL
    loss is computed ONLY on solution tokens -> the objective rewards predicting
    the reasoning, not language-modeling a solution already present in context.
    KL-only (no cycle term)."""
    print(f"Answer-span KD for {num_epochs} epochs ({len(dataloader)} batches/epoch)")
    optimizer = torch.optim.AdamW(stitch.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs * len(dataloader))
    stitch.train()
    target_layer = model_a.model.layers[STITCH_LAYER_A]
    hidden_a = model_a.config.hidden_size

    for epoch in range(num_epochs):
        total = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}")
        for batch_idx, batch in enumerate(pbar):
            optimizer.zero_grad()
            tokens = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            prompt_len = batch["prompt_len"].to(device)

            with torch.no_grad():
                teacher_act = model_b.model(tokens, attention_mask=attn, output_hidden_states=True,
                                            use_cache=False).hidden_states[STITCH_LAYER_B]
                teacher_logits = model_b(tokens, attention_mask=attn, use_cache=False).logits
                student_act = model_a.model(tokens, attention_mask=attn, output_hidden_states=True,
                                            use_cache=False).hidden_states[STITCH_LAYER_A]

            bsz, seq_len, hidden_b = teacher_act.shape
            with torch.no_grad():
                f_b = sae_b.encode(teacher_act.view(-1, hidden_b)).float()
            grafted = sae_a.decode(stitch.forward_down(f_b)).view(bsz, seq_len, hidden_a)
            ref_norm = student_act.float().norm(dim=-1, keepdim=True)
            grafted = grafted * (ref_norm / grafted.norm(dim=-1, keepdim=True).clamp_min(1e-6))
            grafted = grafted.to(torch.bfloat16)

            pos = torch.arange(seq_len, device=device)[None, :]
            graft_mask = (pos < prompt_len[:, None]).unsqueeze(-1)  # [B,T,1] prompt-only
            hook_data = {"g": grafted, "m": graft_mask}

            def injection_hook(module, args, output):
                o = output[0] if isinstance(output, tuple) else output
                new = torch.where(hook_data["m"], hook_data["g"].to(o.dtype), o)
                return (new,) + output[1:] if isinstance(output, tuple) else new

            handle = target_layer.register_forward_hook(injection_hook)
            try:
                grafted_logits = model_a(tokens, attention_mask=attn, use_cache=False).logits
            finally:
                handle.remove()

            V = teacher_logits.size(-1)
            # logits[:, :-1] predict tokens[:, 1:]; keep positions whose target is a solution token
            sol_mask = ((pos[:, 1:] >= prompt_len[:, None]) & attn[:, 1:].bool()).reshape(-1)
            s_sel = grafted_logits[:, :-1].reshape(-1, V)[sol_mask]
            t_sel = teacher_logits[:, :-1].reshape(-1, V)[sol_mask]
            loss = F.kl_div(F.log_softmax(s_sel, dim=-1), F.log_softmax(t_sel, dim=-1),
                            reduction="batchmean", log_target=True)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(stitch.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()
            total += loss.item()
            pbar.set_postfix({"solKL": f"{loss.item():.4f}"})
            if batch_idx % 100 == 0:
                clear_memory()
        print(f"Epoch {epoch + 1}: solution-KL={total / len(dataloader):.4f}")


def train_stitch(model_a, model_b, sae_a, sae_b, stitch, dataloader, num_epochs, lr):
    print(f"Training stitch for {num_epochs} epochs ({len(dataloader)} batches/epoch)")
    optimizer = torch.optim.AdamW(stitch.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs * len(dataloader))
    stitch.train()
    target_layer = model_a.model.layers[STITCH_LAYER_A]
    hidden_a = model_a.config.hidden_size

    for epoch in range(num_epochs):
        total_loss = total_kl = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{num_epochs}")
        for batch_idx, batch in enumerate(pbar):
            optimizer.zero_grad()
            tokens = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)

            with torch.no_grad():
                teacher_hidden = model_b.model(tokens, attention_mask=attn,
                                               output_hidden_states=True, use_cache=False)
                teacher_act = teacher_hidden.hidden_states[STITCH_LAYER_B]
                teacher_logits = model_b(tokens, attention_mask=attn, use_cache=False).logits
                student_hidden = model_a.model(tokens, attention_mask=attn,
                                               output_hidden_states=True, use_cache=False)
                student_act = student_hidden.hidden_states[STITCH_LAYER_A]

            bsz, seq_len, hidden_b = teacher_act.shape
            with torch.no_grad():
                f_b = sae_b.encode(teacher_act.view(-1, hidden_b)).to(torch.float32)
                f_a = sae_a.encode(student_act.view(-1, hidden_a)).to(torch.float32)

            f_b_to_a = stitch.forward_down(f_b)
            f_a_to_b = stitch.forward_up(f_a)
            f_a_cycle = stitch.forward_down(f_a_to_b)
            f_b_cycle = stitch.forward_up(f_b_to_a)

            grafted = sae_a.decode(f_b_to_a).view(bsz, seq_len, hidden_a)
            # Scale-match the grafted activation to the original residual norm
            # (per token). The old code layer-normed this to unit scale (~48),
            # which is ~7x smaller than the real layer-20 residual (~347), so the
            # injected signal was dominated by scale rather than content.
            ref_norm = student_act.float().norm(dim=-1, keepdim=True)
            graft_norm = grafted.norm(dim=-1, keepdim=True).clamp_min(1e-6)
            grafted_scaled = (grafted * (ref_norm / graft_norm)).to(torch.bfloat16)

            hook_data = {"grafted": grafted_scaled}

            def injection_hook(module, args, output):
                if isinstance(output, tuple):
                    return (hook_data["grafted"],) + output[1:]
                return hook_data["grafted"]

            handle = target_layer.register_forward_hook(injection_hook)
            try:
                grafted_logits = model_a(tokens, attention_mask=attn, use_cache=False).logits
            finally:
                handle.remove()

            vocab = teacher_logits.size(-1)
            mask = attn.view(-1).bool()
            teacher_lp = F.log_softmax(teacher_logits.view(-1, vocab)[mask], dim=-1)
            grafted_lp = F.log_softmax(grafted_logits.view(-1, vocab)[mask], dim=-1)
            kl_loss = F.kl_div(grafted_lp, teacher_lp, reduction="batchmean", log_target=True)

            cycle_a = F.mse_loss(f_a_cycle, f_a.detach())
            cycle_b = F.mse_loss(f_b_cycle, f_b.detach())
            loss = kl_loss + 0.5 * (cycle_a + cycle_b)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(stitch.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()
            total_kl += kl_loss.item()
            pbar.set_postfix({"Loss": f"{loss.item():.4f}", "KL": f"{kl_loss.item():.4f}"})
            if batch_idx % 100 == 0:
                clear_memory()
        print(f"Epoch {epoch + 1}: Loss={total_loss / len(dataloader):.4f}, "
              f"KL={total_kl / len(dataloader):.4f}")


def collect_oracle_deltas(model_s, model_it, tokenizer, samples, batch_size, max_samples):
    model_s.eval()
    model_it.eval()
    deltas = []
    samples = samples[:max_samples]
    print(f"Collecting oracle deltas from {len(samples)} samples at layer {STITCH_LAYER_A}...")
    for i in tqdm(range(0, len(samples), batch_size), desc="Oracle deltas"):
        batch = samples[i:i + batch_size]
        prompts = [generate_gsm8k_prompt(s["question"]) for s in batch]
        inputs = tokenizer(prompts, return_tensors="pt", padding=True,
                           truncation=True, max_length=256).to(device)
        attn = inputs["attention_mask"]
        with torch.no_grad():
            h_s = model_s.model(inputs["input_ids"], attention_mask=attn,
                                output_hidden_states=True).hidden_states[STITCH_LAYER_A]
            h_t = model_it.model(inputs["input_ids"], attention_mask=attn,
                                 output_hidden_states=True).hidden_states[STITCH_LAYER_A]
        delta = (h_t - h_s).float()
        for b in range(delta.shape[0]):
            valid = attn[b].sum().item()
            deltas.append(delta[b, :valid, :].cpu())
        clear_memory()
    deltas = torch.cat(deltas, dim=0)
    print(f"Collected {deltas.shape[0]} token deltas, dim={deltas.shape[1]}")
    return deltas


def fit_pca(deltas):
    X = deltas.float()
    X = X - X.mean(dim=0, keepdim=True)
    # SVD on GPU when available (CPU SVD thrashes badly on this pod).
    if torch.cuda.is_available():
        U, S, Vt = torch.linalg.svd(X.to(device), full_matrices=False)
        components, S = Vt.T.cpu(), S.cpu()
    else:
        U, S, Vt = torch.linalg.svd(X, full_matrices=False)
        components = Vt.T
    explained = (S ** 2) / (S ** 2).sum()
    print(f"Cumulative explained var  top-32={explained[:32].sum():.4f}  "
          f"top-64={explained[:64].sum():.4f}  top-128={explained[:128].sum():.4f}")
    return components


def dynamic_grafting_hook(module, args, output):
    is_tuple = isinstance(output, tuple)
    original = output[0] if is_tuple else output
    strength = grafting_context.get("strength", 0.0)
    grafted = grafting_context.get("current_grafted_activation", None)
    if strength == 0.0 or grafted is None:
        return output
    if original.shape[1] != grafted.shape[1]:
        return output
    target_dtype = next(module.parameters()).dtype
    with torch.no_grad():
        orig_f = original.float()
        graft_f = grafted.float()
        # Scale-match graft to the original per-token residual norm. Without this
        # the (raw-decoded) graft enters at the wrong scale and delta_hat ~= -orig,
        # so the oracle projection just ablates orig instead of adding 9B signal.
        graft_f = graft_f * (orig_f.norm(dim=-1, keepdim=True)
                             / graft_f.norm(dim=-1, keepdim=True).clamp_min(1e-6))
        Br = grafting_context.get("oracle_basis", None)
        if Br is not None:
            delta_hat = graft_f - orig_f
            Br_dev = Br.to(dtype=delta_hat.dtype, device=delta_hat.device)
            coeffs = torch.einsum("btd,dr->btr", delta_hat, Br_dev)
            delta_proj = torch.einsum("btr,dr->btd", coeffs, Br_dev)
            graft_f = orig_f + delta_proj
        modified = (1 - strength) * orig_f + strength * graft_f
        modified = modified.to(dtype=target_dtype)
    return (modified,) + output[1:] if is_tuple else modified


def evaluate(model_a, model_b, sae_a, sae_b, stitch, tokenizer, samples,
             principal_components, rank, strength, batch_size):
    Br = None
    if principal_components is not None and rank > 0:
        Br = principal_components[:, :rank].contiguous()

    correct = total = 0
    target_layer = model_a.model.layers[STITCH_LAYER_A]
    target_layer._forward_hooks.clear()
    handle = target_layer.register_forward_hook(dynamic_grafting_hook)

    model_a.eval()
    model_b.eval()
    stitch.eval()
    try:
        for i in tqdm(range(0, len(samples), batch_size), desc=f"s={strength} r={rank}"):
            batch = samples[i:i + batch_size]
            prompts = [generate_gsm8k_prompt(s["question"]) for s in batch]
            gold = [extract_numerical_answer(s["answer"]) for s in batch]
            inputs = tokenizer(prompts, return_tensors="pt", padding=True,
                               truncation=True, max_length=512).to(device)

            grafting_context["strength"] = strength
            grafting_context["oracle_basis"] = Br

            if strength > 0.0:
                with torch.no_grad():
                    out_b = model_b.model(inputs["input_ids"],
                                          attention_mask=inputs.get("attention_mask"),
                                          output_hidden_states=True)
                    teacher_act = out_b.hidden_states[STITCH_LAYER_B]
                    bsz, seq_len, hidden_b = teacher_act.shape
                    f_b = sae_b.encode(teacher_act.view(-1, hidden_b)).float()
                    f_b_to_a = stitch.forward_down(f_b)
                    grafted = sae_a.decode(f_b_to_a).view(bsz, seq_len, -1)
                    # Store raw decode; the hook scale-matches per-token to orig.
                    grafting_context["current_grafted_activation"] = grafted
            else:
                grafting_context["current_grafted_activation"] = None

            with torch.no_grad():
                gen = model_a.generate(**inputs, max_new_tokens=MAX_NEW_TOKENS,
                                       do_sample=False, pad_token_id=tokenizer.eos_token_id)
            responses = tokenizer.batch_decode(
                gen[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
            for resp, g in zip(responses, gold):
                if is_correct(extract_numerical_answer(resp), g):
                    correct += 1
                total += 1
    finally:
        handle.remove()

    acc = correct / total if total else 0.0
    print(f"-> strength={strength} rank={rank}: acc={acc:.4f} ({correct}/{total})")
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train-data", choices=["openwebtext", "gsm8k", "gsm8k_answer"],
                    default="openwebtext",
                    help="Distillation data/objective: openwebtext, gsm8k (math LM), or "
                         "gsm8k_answer (answer-span KD: prompt-only graft, solution-only KL).")
    ap.add_argument("--answer-max-len", type=int, default=384)
    ap.add_argument("--train-samples", type=int, default=5000)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--train-batch-size", type=int, default=4)
    ap.add_argument("--eval-batch-size", type=int, default=8)
    ap.add_argument("--eval-samples", type=int, default=1000)
    ap.add_argument("--oracle-samples", type=int, default=100)
    ap.add_argument("--bottleneck", type=int, default=64)
    ap.add_argument("--strengths", type=float, nargs="+",
                    default=[0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0])
    ap.add_argument("--ranks", type=int, nargs="+", default=[16, 32, 64, 128])
    ap.add_argument("--proj-strengths", type=float, nargs="+", default=[0.5, 0.7, 1.0])
    ap.add_argument("--stitch-path", default="bottleneck_stitch.pth")
    ap.add_argument("--load-stitch", action="store_true",
                    help="Load a pre-trained stitch from --stitch-path instead of training.")
    ap.add_argument("--train-only", action="store_true",
                    help="Train + save the stitch, then exit (skip oracle + eval).")
    ap.add_argument("--out", default="results/graft_eval.json")
    ap.add_argument("--lite", action="store_true",
                    help="Smoke test: tiny train + 20 eval samples + 2 configs.")
    args = ap.parse_args()

    if args.lite:
        args.train_samples = 200
        args.epochs = 1
        args.eval_samples = 20
        args.oracle_samples = 20
        args.strengths = [0.0, 1.0]
        args.ranks = [64]
        args.proj_strengths = [1.0]

    if not os.environ.get("HF_TOKEN"):
        print("WARNING: HF_TOKEN not set; gated Gemma downloads may fail.")
    else:
        from huggingface_hub import login
        login(token=os.environ["HF_TOKEN"])

    tokenizer, model_a, model_b = load_models()
    sae_a, sae_b = load_saes()
    dim_a, dim_b = sae_a.cfg.d_sae, sae_b.cfg.d_sae

    stitch = BottleneckStitch(dim_a, dim_b, bottleneck_dim=args.bottleneck).to(device)
    if args.load_stitch and os.path.exists(args.stitch_path):
        stitch.load_state_dict(torch.load(args.stitch_path, map_location=device))
        print(f"Loaded stitch from {args.stitch_path}")
    else:
        if args.train_data == "gsm8k_answer":
            dataloader = build_gsm8k_answer_dataloader(
                tokenizer, args.train_samples, args.train_batch_size, args.answer_max_len)
            train_stitch_answer_span(
                model_a, model_b, sae_a, sae_b, stitch, dataloader, args.epochs, args.lr)
        else:
            if args.train_data == "gsm8k":
                dataloader = build_gsm8k_dataloader(tokenizer, args.train_samples, args.train_batch_size)
            else:
                dataloader = build_dataloader(tokenizer, args.train_samples, args.train_batch_size)
            train_stitch(model_a, model_b, sae_a, sae_b, stitch, dataloader, args.epochs, args.lr)
        torch.save(stitch.state_dict(), args.stitch_path)
        print(f"Saved stitch to {args.stitch_path}")

    if args.train_only:
        print("train-only: stitch saved, exiting before oracle/eval.")
        return

    # Build oracle from gemma-2-2b-it deltas.
    from transformers import AutoModelForCausalLM
    eval_samples = load_gsm8k("test", args.eval_samples)
    print("Loading gemma-2-2b-it for oracle deltas...")
    model_it = AutoModelForCausalLM.from_pretrained(
        MODEL_IT_ID, torch_dtype=torch.bfloat16, device_map="auto", low_cpu_mem_usage=True)
    for p in model_it.parameters():
        p.requires_grad = False
    deltas = collect_oracle_deltas(model_a, model_it, tokenizer, eval_samples,
                                   args.eval_batch_size, args.oracle_samples)
    principal_components = fit_pca(deltas)
    del model_it, deltas
    clear_memory()

    results = {}
    print("\n=== PHASE 1: baseline (no oracle projection) ===")
    for s in args.strengths:
        results[f"baseline_s{s}"] = evaluate(
            model_a, model_b, sae_a, sae_b, stitch, tokenizer, eval_samples,
            None, 0, s, args.eval_batch_size)

    print("\n=== PHASE 2: oracle-projected stitch ===")
    for rank in args.ranks:
        if rank > principal_components.shape[1]:
            print(f"Skipping rank {rank} (only {principal_components.shape[1]} comps)")
            continue
        for s in args.proj_strengths:
            results[f"proj_r{rank}_s{s}"] = evaluate(
                model_a, model_b, sae_a, sae_b, stitch, tokenizer, eval_samples,
                principal_components, rank, s, args.eval_batch_size)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"config": {k: v for k, v in vars(args).items()}, "results": results}, f, indent=2)

    print("\n=== RESULTS ===")
    for k, v in results.items():
        print(f"  {k:<22s} {v:.4f}")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()

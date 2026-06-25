"""Multi-layer SAE-feature grafting (9B -> 2B) with answer-span KD.

Extends the single-layer experiment to graft at several layer pairs at once,
each with its own GemmaScope SAE pair and bottleneck stitch. Uses the scale fix
(per-token norm match) and the answer-span objective (graft prompt tokens only,
KL on solution tokens only). No oracle projection in v1 (kept lean/fast).

Hypothesis: reasoning is distributed across layers, so grafting one layer can't
transfer it; grafting several mid/late layers jointly might.

Env: HF_TOKEN required.
"""
import argparse
import gc
import json
import os

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm.auto import tqdm

from eval_common import (
    extract_numerical_answer, generate_gsm8k_prompt, is_correct, load_gsm8k,
)

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(min(16, os.cpu_count() or 8))

MODEL_A_ID = "google/gemma-2-2b"
MODEL_B_ID = "google/gemma-2-9b"
# (2B layer, 9B layer) pairs, roughly proportional in the mid/late reasoning band.
DEFAULT_PAIRS = [(16, 24), (20, 30), (24, 36)]


def clear_memory():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class TokenizedDataset(Dataset):
    def __init__(self, data):
        self.data = data

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


class BottleneckStitch(torch.nn.Module):
    def __init__(self, dim_a, dim_b, bottleneck_dim=64):
        super().__init__()
        self.down_compress = torch.nn.Linear(dim_b, bottleneck_dim)
        self.down_expand = torch.nn.Linear(bottleneck_dim, dim_a)
        for m in [self.down_compress, self.down_expand]:
            torch.nn.init.xavier_uniform_(m.weight)
            torch.nn.init.zeros_(m.bias)

    def forward_down(self, x):
        return self.down_expand(F.gelu(self.down_compress(x)))


def load_models():
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    tok = AutoTokenizer.from_pretrained(MODEL_A_ID)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16,
                             bnb_4bit_use_double_quant=True)
    print("Loading 2B + 9B...")
    a = AutoModelForCausalLM.from_pretrained(MODEL_A_ID, torch_dtype=torch.bfloat16,
                                             device_map="auto", low_cpu_mem_usage=True)
    b = AutoModelForCausalLM.from_pretrained(MODEL_B_ID, torch_dtype=torch.bfloat16,
                                             quantization_config=bnb, device_map="auto",
                                             low_cpu_mem_usage=True)
    for p in a.parameters():
        p.requires_grad = False
    for p in b.parameters():
        p.requires_grad = False
    return tok, a, b


def load_saes(pairs):
    from sae_lens import SAE
    sae2b, sae9b = {}, {}
    for l2, l9 in pairs:
        if l2 not in sae2b:
            print(f"SAE 2B layer {l2}...")
            sae2b[l2] = SAE.from_pretrained(
                release="gemma-scope-2b-pt-res-canonical",
                sae_id=f"layer_{l2}/width_16k/canonical", device=device)
            for p in sae2b[l2].parameters():
                p.requires_grad = False
        if l9 not in sae9b:
            print(f"SAE 9B layer {l9}...")
            sae9b[l9] = SAE.from_pretrained(
                release="gemma-scope-9b-pt-res-canonical",
                sae_id=f"layer_{l9}/width_16k/canonical", device=device)
            for p in sae9b[l9].parameters():
                p.requires_grad = False
    return sae2b, sae9b


def build_answer_dataloader(tok, num_samples, batch_size, max_len):
    from datasets import load_dataset
    ds = load_dataset("openai/gsm8k", "main", split="train")
    n = min(num_samples, len(ds))
    data = []
    for i in tqdm(range(n), desc="Tokenizing answer-span"):
        ex = ds[i]
        prompt = generate_gsm8k_prompt(ex["question"])
        full = prompt + " " + ex["answer"]
        plen = min(len(tok(prompt)["input_ids"]), max_len)
        enc = tok(full, truncation=True, max_length=max_len, padding="max_length",
                  return_tensors="pt")
        data.append({"input_ids": enc["input_ids"][0], "attention_mask": enc["attention_mask"][0],
                     "prompt_len": plen})
    print(f"Built {len(data)} answer-span examples")
    return DataLoader(TokenizedDataset(data), batch_size=batch_size, shuffle=True)


def compute_graft(model_b_hidden_l9, sae9b_l9, sae2b_l2, stitch, ref_hidden_l2):
    """9B layer rep -> 2B-shaped grafted activation, scale-matched to ref (per token)."""
    B, T, hb = model_b_hidden_l9.shape
    with torch.no_grad():
        f_b = sae9b_l9.encode(model_b_hidden_l9.view(-1, hb)).float()
    g = sae2b_l2.decode(stitch.forward_down(f_b)).view(B, T, -1)
    g = g * (ref_hidden_l2.float().norm(dim=-1, keepdim=True)
             / g.norm(dim=-1, keepdim=True).clamp_min(1e-6))
    return g


def train(tok, model_a, model_b, sae2b, sae9b, stitches, pairs, dataloader, epochs, lr):
    params = [p for s in stitches.values() for p in s.parameters()]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * len(dataloader))
    for s in stitches.values():
        s.train()
    layers = {l2: model_a.model.layers[l2] for l2, _ in pairs}

    box = {}  # batch-scoped: {'mask':..., 'graft':{l2:tensor}}

    def make_hook(l2):
        def hook(m, a, o):
            out = o[0] if isinstance(o, tuple) else o
            new = torch.where(box["mask"], box["graft"][l2].to(out.dtype), out)
            return (new,) + o[1:] if isinstance(o, tuple) else new
        return hook

    for epoch in range(epochs):
        total = 0.0
        pbar = tqdm(dataloader, desc=f"Epoch {epoch + 1}/{epochs}")
        for bi, batch in enumerate(pbar):
            opt.zero_grad()
            tokens = batch["input_ids"].to(device)
            attn = batch["attention_mask"].to(device)
            plen = batch["prompt_len"].to(device)

            with torch.no_grad():
                tb = model_b.model(tokens, attention_mask=attn, output_hidden_states=True, use_cache=False)
                teacher_logits = model_b(tokens, attention_mask=attn, use_cache=False).logits
                sa = model_a.model(tokens, attention_mask=attn, output_hidden_states=True, use_cache=False)

            T = tokens.shape[1]
            pos = torch.arange(T, device=device)[None, :]
            box["mask"] = (pos < plen[:, None]).unsqueeze(-1)
            box["graft"] = {}
            for l2, l9 in pairs:
                box["graft"][l2] = compute_graft(
                    tb.hidden_states[l9], sae9b[l9], sae2b[l2], stitches[(l2, l9)],
                    sa.hidden_states[l2]).to(torch.bfloat16)

            handles = [layers[l2].register_forward_hook(make_hook(l2)) for l2, _ in pairs]
            try:
                grafted_logits = model_a(tokens, attention_mask=attn, use_cache=False).logits
            finally:
                for h in handles:
                    h.remove()

            V = teacher_logits.size(-1)
            sol = ((pos[:, 1:] >= plen[:, None]) & attn[:, 1:].bool()).reshape(-1)
            s_sel = grafted_logits[:, :-1].reshape(-1, V)[sol]
            t_sel = teacher_logits[:, :-1].reshape(-1, V)[sol]
            loss = F.kl_div(F.log_softmax(s_sel, -1), F.log_softmax(t_sel, -1),
                            reduction="batchmean", log_target=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            total += loss.item()
            pbar.set_postfix({"solKL": f"{loss.item():.4f}"})
            if bi % 100 == 0:
                clear_memory()
        print(f"Epoch {epoch + 1}: solution-KL={total / len(dataloader):.4f}")


def evaluate(tok, model_a, model_b, sae2b, sae9b, stitches, pairs, samples,
             strength, batch_size, max_new_tokens):
    layers = {l2: model_a.model.layers[l2] for l2, _ in pairs}
    for l2, _ in pairs:
        layers[l2]._forward_hooks.clear()
    ctx = {"strength": strength, "graft": {}}

    def make_hook(l2):
        def hook(m, a, o):
            out = o[0] if isinstance(o, tuple) else o
            g = ctx["graft"].get(l2)
            s = ctx["strength"]
            if s == 0.0 or g is None or out.shape[1] != g.shape[1]:
                return o
            of = out.float()
            gf = g.float()
            gf = gf * (of.norm(dim=-1, keepdim=True) / gf.norm(dim=-1, keepdim=True).clamp_min(1e-6))
            mod = ((1 - s) * of + s * gf).to(out.dtype)
            return (mod,) + o[1:] if isinstance(o, tuple) else mod
        return hook

    handles = [layers[l2].register_forward_hook(make_hook(l2)) for l2, _ in pairs]
    correct = total = 0
    try:
        for i in tqdm(range(0, len(samples), batch_size), desc=f"s={strength}"):
            batch = samples[i:i + batch_size]
            prompts = [generate_gsm8k_prompt(s["question"]) for s in batch]
            gold = [extract_numerical_answer(s["answer"]) for s in batch]
            inputs = tok(prompts, return_tensors="pt", padding=True, truncation=True,
                         max_length=512).to(device)
            ctx["strength"] = strength
            if strength > 0.0:
                with torch.no_grad():
                    tb = model_b.model(inputs["input_ids"], attention_mask=inputs.get("attention_mask"),
                                       output_hidden_states=True)
                    ctx["graft"] = {}
                    for l2, l9 in pairs:
                        th = tb.hidden_states[l9]
                        B, T, hb = th.shape
                        f_b = sae9b[l9].encode(th.view(-1, hb)).float()
                        g = sae2b[l2].decode(stitches[(l2, l9)].forward_down(f_b)).view(B, T, -1)
                        ctx["graft"][l2] = g  # hook scale-matches to orig
            else:
                ctx["graft"] = {}
            with torch.no_grad():
                gen = model_a.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                       pad_token_id=tok.eos_token_id)
            for resp, gd in zip(tok.batch_decode(gen[:, inputs["input_ids"].shape[1]:],
                                                 skip_special_tokens=True), gold):
                if is_correct(extract_numerical_answer(resp), gd):
                    correct += 1
                total += 1
    finally:
        for h in handles:
            h.remove()
    acc = correct / total if total else 0.0
    print(f"-> strength={strength}: acc={acc:.4f} ({correct}/{total})")
    return acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pairs", default="16,24;20,30;24,36",
                    help="Semicolon-separated 2B,9B layer pairs.")
    ap.add_argument("--train-samples", type=int, default=7473)
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--train-batch-size", type=int, default=4)
    ap.add_argument("--answer-max-len", type=int, default=384)
    ap.add_argument("--bottleneck", type=int, default=64)
    ap.add_argument("--eval-samples", type=int, default=200)
    ap.add_argument("--eval-batch-size", type=int, default=48)
    ap.add_argument("--max-new-tokens", type=int, default=300)
    ap.add_argument("--strengths", type=float, nargs="+", default=[0, 0.3, 0.5, 0.7, 1.0])
    ap.add_argument("--stitch-path", default="multilayer_stitch.pth")
    ap.add_argument("--load-stitch", action="store_true")
    ap.add_argument("--out", default="results/multilayer.json")
    args = ap.parse_args()

    pairs = [tuple(int(x) for x in p.split(",")) for p in args.pairs.split(";")]
    print(f"Layer pairs (2B<-9B): {pairs}")

    if os.environ.get("HF_TOKEN"):
        from huggingface_hub import login
        login(token=os.environ["HF_TOKEN"])

    tok, model_a, model_b = load_models()
    sae2b, sae9b = load_saes(pairs)
    dim = sae2b[pairs[0][0]].cfg.d_sae
    stitches = {(l2, l9): BottleneckStitch(sae2b[l2].cfg.d_sae, sae9b[l9].cfg.d_sae,
                                           args.bottleneck).to(device) for l2, l9 in pairs}

    if args.load_stitch and os.path.exists(args.stitch_path):
        sd = torch.load(args.stitch_path, map_location=device)
        for k in stitches:
            stitches[k].load_state_dict(sd[str(k)])
        print("Loaded stitches.")
    else:
        dl = build_answer_dataloader(tok, args.train_samples, args.train_batch_size, args.answer_max_len)
        train(tok, model_a, model_b, sae2b, sae9b, stitches, pairs, dl, args.epochs, args.lr)
        torch.save({str(k): v.state_dict() for k, v in stitches.items()}, args.stitch_path)
        print(f"Saved stitches to {args.stitch_path}")

    samples = load_gsm8k("test", args.eval_samples)
    results = {}
    for s in args.strengths:
        results[f"s{s}"] = evaluate(tok, model_a, model_b, sae2b, sae9b, stitches, pairs,
                                    samples, s, args.eval_batch_size, args.max_new_tokens)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"pairs": pairs, "config": vars(args), "results": results}, f, indent=2)
    print("\n=== MULTI-LAYER RESULTS ===")
    for k, v in results.items():
        print(f"  {k:<8s} {v:.4f}")
    print(f"Saved to {args.out}")


if __name__ == "__main__":
    main()

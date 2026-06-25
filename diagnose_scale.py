"""Diagnostic: is the eval-time grafting corrupted by a scale mismatch?

Hypothesis (from review): at eval, `graft_f` is layer-normed (~unit scale) while
`orig_f` is the raw layer-20 residual (large norm). If so, delta_hat = graft_f -
orig_f is dominated by -orig_f, and the oracle projection mostly *subtracts* a
slice of the original activation rather than *adding* the 9B-derived signal.

This script runs ONE forward pass over a few GSM8K prompts with a capture hook and
reports the relevant norms/cosines. No generation -> cheap.

Reuses components from graft_eval.py. Requires HF_TOKEN and the trained
bottleneck_stitch.pth (already cached on the pod).
"""
import argparse
import os

import torch
import torch.nn.functional as F

import graft_eval as G
from eval_common import generate_gsm8k_prompt, load_gsm8k

device = G.device


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stitch-path", default="bottleneck_stitch.pth")
    ap.add_argument("--oracle-samples", type=int, default=100)
    ap.add_argument("--diag-samples", type=int, default=16)
    ap.add_argument("--rank", type=int, default=64)
    ap.add_argument("--bottleneck", type=int, default=64)
    args = ap.parse_args()

    if os.environ.get("HF_TOKEN"):
        from huggingface_hub import login
        login(token=os.environ["HF_TOKEN"])

    tokenizer, model_a, model_b = G.load_models()
    sae_a, sae_b = G.load_saes()
    dim_a, dim_b = sae_a.cfg.d_sae, sae_b.cfg.d_sae

    stitch = G.BottleneckStitch(dim_a, dim_b, bottleneck_dim=args.bottleneck).to(device)
    stitch.load_state_dict(torch.load(args.stitch_path, map_location=device))
    stitch.eval()
    print(f"Loaded stitch from {args.stitch_path}")

    # Build oracle exactly like the eval does (IT-2B - base-2B deltas on GSM8K).
    from transformers import AutoModelForCausalLM
    eval_samples = load_gsm8k("test", max(args.oracle_samples, args.diag_samples))
    model_it = AutoModelForCausalLM.from_pretrained(
        G.MODEL_IT_ID, torch_dtype=torch.bfloat16, device_map="auto", low_cpu_mem_usage=True)
    for p in model_it.parameters():
        p.requires_grad = False
    deltas = G.collect_oracle_deltas(model_a, model_it, tokenizer, eval_samples,
                                     8, args.oracle_samples)
    pcs = G.fit_pca(deltas)
    del model_it, deltas
    G.clear_memory()
    Br = pcs[:, :args.rank].contiguous().to(device)

    # Prompts for diagnosis.
    batch = eval_samples[:args.diag_samples]
    prompts = [generate_gsm8k_prompt(s["question"]) for s in batch]
    inputs = tokenizer(prompts, return_tensors="pt", padding=True,
                       truncation=True, max_length=512).to(device)
    attn = inputs["attention_mask"]

    # Grafted activation, EXACTLY as in eval (raw decode + layer-normed version).
    with torch.no_grad():
        out_b = model_b.model(inputs["input_ids"], attention_mask=attn,
                              output_hidden_states=True)
        teacher_act = out_b.hidden_states[G.STITCH_LAYER_B]
        bsz, seq_len, hidden_b = teacher_act.shape
        f_b = sae_b.encode(teacher_act.view(-1, hidden_b)).float()
        f_b_to_a = stitch.forward_down(f_b)
        graft_raw = sae_a.decode(f_b_to_a).view(bsz, seq_len, -1).float()
        graft_ln = F.layer_norm(graft_raw, [graft_raw.shape[-1]])

    # Capture the real layer-20 residual (orig_f) via a forward hook.
    captured = {}
    target_layer = model_a.model.layers[G.STITCH_LAYER_A]
    target_layer._forward_hooks.clear()

    def capture_hook(module, a, output):
        captured["orig"] = (output[0] if isinstance(output, tuple) else output).float().detach()

    h = target_layer.register_forward_hook(capture_hook)
    with torch.no_grad():
        model_a(**inputs)
    h.remove()
    orig = captured["orig"]  # [B, T, D]

    # Flatten over valid (non-pad) tokens.
    mask = attn.bool().view(-1)
    D = orig.shape[-1]
    orig_f = orig.view(-1, D)[mask]
    graft_ln_f = graft_ln.view(-1, D)[mask]
    graft_raw_f = graft_raw.view(-1, D)[mask]

    def n(x):
        return x.norm(dim=-1)

    def cos(a, b):
        return F.cosine_similarity(a, b, dim=-1)

    delta_hat = graft_ln_f - orig_f
    coeffs = delta_hat @ Br
    delta_proj = coeffs @ Br.T
    proj_orig = (orig_f @ Br) @ Br.T
    proj_graft = (graft_ln_f @ Br) @ Br.T

    print("\n" + "=" * 64)
    print(f"SCALE DIAGNOSTIC  (rank={args.rank}, tokens={orig_f.shape[0]})")
    print("=" * 64)
    print(f"||orig_f||              mean={n(orig_f).mean():8.3f}  median={n(orig_f).median():8.3f}")
    print(f"||graft_f (layernorm)|| mean={n(graft_ln_f).mean():8.3f}  median={n(graft_ln_f).median():8.3f}")
    print(f"||graft_f (raw decode)||mean={n(graft_raw_f).mean():8.3f}  median={n(graft_raw_f).median():8.3f}")
    print(f"  -> ratio ||graft_ln|| / ||orig|| = {(n(graft_ln_f)/n(orig_f)).mean():.4f}")
    print(f"  -> ratio ||graft_raw||/ ||orig|| = {(n(graft_raw_f)/n(orig_f)).mean():.4f}")
    print("-" * 64)
    print(f"||delta_hat||           mean={n(delta_hat).mean():8.3f}")
    print(f"cos(delta_hat, orig_f)  mean={cos(delta_hat, orig_f).mean():.4f}   "
          f"(near -1 => delta is dominated by -orig)")
    print(f"cos(delta_hat, -orig_f) mean={cos(delta_hat, -orig_f).mean():.4f}")
    print("-" * 64)
    print(f"||delta_proj||          mean={n(delta_proj).mean():8.3f}")
    print(f"  -> ratio ||delta_proj|| / ||orig|| = {(n(delta_proj)/n(orig_f)).mean():.4f}  "
          f"(this is the effective edit at strength=1)")
    print(f"cos(delta_proj, -proj_orig) mean={cos(delta_proj, -proj_orig).mean():.4f}   "
          f"(near +1 => projection mostly REMOVES orig's in-subspace component)")
    print(f"||proj(orig_f)||        mean={n(proj_orig).mean():8.3f}")
    print(f"||proj(graft_ln)||      mean={n(proj_graft).mean():8.3f}")
    print(f"  -> in-subspace, orig is {(n(proj_orig)/n(proj_graft)).mean():.2f}x larger than graft")
    print("=" * 64)
    print("VERDICT: if graft/orig ratio << 1 and cos(delta_hat,-orig)~1, the")
    print("projection is subtracting orig, not adding 9B signal -> scale fix needed.")


if __name__ == "__main__":
    main()

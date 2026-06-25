"""Fast GSM8K baselines with vLLM.

Computes GSM8K accuracy for plain (non-grafted) models. These are the baselines
the experiment needs to be able to claim a positive result:
  - google/gemma-2-2b      (base student; == grafted eval at strength 0)
  - google/gemma-2-2b-it   (the model the oracle delta is built from -- key confound check)
  - google/gemma-2-9b      (teacher ceiling)
  - google/gemma-2-9b-it   (optional instruction-tuned ceiling)

vLLM is used because these are pure generation workloads (no activation
grafting), where continuous batching gives a 10-50x speedup over HF .generate().

Usage:
  python run_baselines.py --models google/gemma-2-2b google/gemma-2-2b-it google/gemma-2-9b -n 1000
  python run_baselines.py --lite        # quick 50-sample smoke test on the 2B base
"""
import argparse
import gc
import json
import time

from eval_common import (
    MAX_NEW_TOKENS,
    extract_numerical_answer,
    generate_gsm8k_prompt,
    is_correct,
    load_gsm8k,
)


def eval_model(model_id: str, samples, max_model_len: int, gpu_mem_util: float):
    """Load a model in vLLM, greedily generate, return accuracy + timing."""
    from vllm import LLM, SamplingParams

    print(f"\n{'=' * 70}\nMODEL: {model_id}\n{'=' * 70}")
    t0 = time.time()
    llm = LLM(
        model=model_id,
        dtype="bfloat16",
        gpu_memory_utilization=gpu_mem_util,
        max_model_len=max_model_len,
        enforce_eager=False,
        trust_remote_code=True,
    )
    load_s = time.time() - t0

    prompts = [generate_gsm8k_prompt(s["question"]) for s in samples]
    gold = [extract_numerical_answer(s["answer"]) for s in samples]

    sampling = SamplingParams(temperature=0.0, max_tokens=MAX_NEW_TOKENS)

    t0 = time.time()
    outputs = llm.generate(prompts, sampling)
    gen_s = time.time() - t0

    correct = 0
    for out, g in zip(outputs, gold):
        pred = extract_numerical_answer(out.outputs[0].text)
        if is_correct(pred, g):
            correct += 1
    acc = correct / len(samples)

    print(f"-> {model_id}: acc={acc:.4f} ({correct}/{len(samples)}) | "
          f"load={load_s:.1f}s gen={gen_s:.1f}s ({len(samples)/gen_s:.1f} q/s)")

    # Free the engine before loading the next model.
    del llm
    gc.collect()
    try:
        import torch
        torch.cuda.empty_cache()
    except Exception:
        pass

    return {"model": model_id, "accuracy": acc, "correct": correct,
            "total": len(samples), "load_s": load_s, "gen_s": gen_s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=[
        "google/gemma-2-2b", "google/gemma-2-2b-it", "google/gemma-2-9b",
    ])
    ap.add_argument("-n", "--num-samples", type=int, default=1000)
    ap.add_argument("--split", default="test")
    ap.add_argument("--max-model-len", type=int, default=1024)
    ap.add_argument("--gpu-mem-util", type=float, default=0.90)
    ap.add_argument("--out", default="results/baselines.json")
    ap.add_argument("--lite", action="store_true",
                    help="Quick smoke test: 50 samples, base 2B only.")
    args = ap.parse_args()

    if args.lite:
        args.num_samples = 50
        args.models = ["google/gemma-2-2b"]

    samples = load_gsm8k(args.split, args.num_samples)
    print(f"Loaded {len(samples)} GSM8K {args.split} samples")

    results = [eval_model(m, samples, args.max_model_len, args.gpu_mem_util)
               for m in args.models]

    import os
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump({"config": vars(args), "results": results}, f, indent=2)

    print(f"\n{'=' * 70}\nBASELINE SUMMARY\n{'=' * 70}")
    for r in results:
        print(f"  {r['model']:<28s} acc={r['accuracy']:.4f} ({r['correct']}/{r['total']})")
    print(f"\nSaved to {args.out}")


if __name__ == "__main__":
    main()

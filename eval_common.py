"""Shared GSM8K prompting + answer extraction.

Kept identical across the vLLM baseline eval and the HF grafted eval so that
accuracy numbers are directly comparable. The prompt is the same few-shot
template used in the original Oracle_1000_eval notebook.
"""
import re
from datasets import load_dataset

MAX_NEW_TOKENS = 400


def generate_gsm8k_prompt(question: str) -> str:
    """Few-shot prompt with one worked example using the #### answer format."""
    return (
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


def extract_numerical_answer(text: str):
    """Parse a numeric answer: #### format, 'the answer is X', then last-number."""
    ans_match = re.search(r"####\s*(-?[\d,.]+)", text)
    if ans_match:
        try:
            return float(ans_match.group(1).replace(",", ""))
        except ValueError:
            pass

    ans_match = re.search(r"answer is\s*(-?[\d,.]+)", text, re.IGNORECASE)
    if ans_match:
        try:
            return float(ans_match.group(1).replace(",", ""))
        except ValueError:
            pass

    numbers = re.findall(r"-?[\d,.]+", text)
    if numbers:
        try:
            return float(numbers[-1].rstrip(".").replace(",", ""))
        except ValueError:
            return None
    return None


def is_correct(predicted, gold) -> bool:
    return (
        predicted is not None
        and gold is not None
        and abs(predicted - gold) < 0.01
    )


def load_gsm8k(split: str = "test", n: int | None = None):
    """Return a list of GSM8K records ({'question', 'answer'})."""
    ds = load_dataset("openai/gsm8k", "main", split=split)
    if n is not None:
        ds = ds.select(range(min(n, len(ds))))
    return list(ds)

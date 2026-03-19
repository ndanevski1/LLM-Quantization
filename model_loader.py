import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import config

def load_baseline_model():
    """Loads the pure, unquantized baseline model in BF16 (or FP16)."""
    print(f"Loading {config.MODEL_ID} in {config.COMPUTE_DTYPE}...")
    
    tokenizer = AutoTokenizer.from_pretrained(
        config.MODEL_ID, 
        cache_dir=config.CACHE_DIR
    )
    tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        config.MODEL_ID,
        torch_dtype=config.COMPUTE_DTYPE,
        cache_dir=config.CACHE_DIR,
        device_map="auto",
        attn_implementation="sdpa"
    )
    
    return model, tokenizer
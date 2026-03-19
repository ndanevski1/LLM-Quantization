from datasets import load_dataset
from model_loader import load_baseline_model
from run_baseline import run_baseline
from run_stress_test import run_layer_sweep
from report_generator import generate_sensitivity_map
from quantization_utils import clear_memory
import config

import json # <-- Add this to the top of main.py
from datasets import load_dataset

def load_evaluation_data(tokenizer):
    print("Loading Datasets...")
    
    # 1. Load WikiText-2 (For Log-Perplexity)
    # wiki_data = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    # wiki_text = "\n\n".join(wiki_data["text"])
    # wikitext_encodings = tokenizer(wiki_text, return_tensors="pt")
    wikitext_encodings = None # Placeholder since we're not evaluating WikiText in this run
    
    # 2. Load FACTS Parametric Dataset from JSON
    with open("facts.json", "r") as f:
        facts_dataset = json.load(f)
        
    print(f"Loaded {len(facts_dataset)} factual prompts.")
    
    return facts_dataset, wikitext_encodings
def main():
    print("Initializing Project: QSA v2.0 (Mistral-7B Edition)")
    
    # 1. Load Model
    model, tokenizer = load_baseline_model()
    
    # 2. Load Data
    facts_dataset, wikitext_encodings = load_evaluation_data(tokenizer)
    
    # 3. Establish Baseline
    baseline_acc, baseline_log_ppl = run_baseline(model, tokenizer, facts_dataset, wikitext_encodings)
    clear_memory()
    
    # 4. Execute Stress Test
    run_layer_sweep(model, tokenizer, facts_dataset, wikitext_encodings, baseline_acc, baseline_log_ppl)
    
    # 5. Generate Reports
    generate_sensitivity_map()
    print("Project Execution Complete.")

if __name__ == "__main__":
    main()
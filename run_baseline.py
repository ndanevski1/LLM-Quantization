import config
from evaluation_metrics import evaluate_facts_batched
import json

def run_baseline(model, tokenizer, facts_dataset, wikitext_encodings=None):
    print("--- Running Baseline (Pure BF16) ---")
    
    # Unpack the tuple
    baseline_acc, baseline_details = evaluate_facts_batched(model, tokenizer, facts_dataset)
    
    print(f"Baseline Accuracy: {baseline_acc:.4f}")
    
    # Save the baseline details so you can compare the quantized errors against it
    with open(config.DETAILED_RESULTS_JSON.replace(".json", "_baseline.json"), "w") as f:
        json.dump({"baseline": baseline_details}, f, indent=4)
        
    return baseline_acc, 1.0 # Placeholder for log-perplexity since we're not evaluating WikiText in this run
import csv
import json
import config
from quantization_utils import extract_layer_state_dict, inject_nf4_layer, restore_layer_to_bf16, print_vram_footprint
from evaluation_metrics import evaluate_facts_batched

def run_layer_sweep(model, tokenizer, facts_dataset, wikitext_encodings, baseline_acc, baseline_log_ppl):
    results = []
    master_detailed_log = {} # Dictionary to hold all layers
    
    print_vram_footprint("Baseline Pure BF16")
    
    for layer_idx in range(config.NUM_LAYERS):
        print(f"\n--- Testing Layer {layer_idx} ---")
        
        # 1. Isolate
        backup_state = extract_layer_state_dict(model, layer_idx)
        
        # 2. Compress
        inject_nf4_layer(model, layer_idx)
        print_vram_footprint(f"Layer {layer_idx} Quantized")
        
        # 3. Evaluate (Unpacking the new tuple)
        acc, detailed_log = evaluate_facts_batched(model, tokenizer, facts_dataset)
        
        delta_acc = baseline_acc - acc
        
        results.append({
            "layer": layer_idx,
            "accuracy": acc,
            "delta_accuracy": delta_acc
        })
        
        
        master_detailed_log[f"Layer_{layer_idx}"] = detailed_log
        
        print(f"Layer {layer_idx} | Delta Acc: {delta_acc:.4f}")
        
        # 4. Revert
        restore_layer_to_bf16(model, layer_idx, backup_state)

        with open(config.RESULTS_CSV, 'w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=results[0].keys())
            writer.writeheader()
            writer.writerows(results)
        
        with open(config.DETAILED_RESULTS_JSON, 'w') as f:
            json.dump(master_detailed_log, f, indent=4)
            
    return results
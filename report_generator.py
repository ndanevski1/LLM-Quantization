import pandas as pd
import matplotlib.pyplot as plt
import config

def generate_sensitivity_map():
    df = pd.read_csv(config.RESULTS_CSV)
    
    fig, ax1 = plt.subplots(figsize=(12, 6))

    color = 'tab:red'
    ax1.set_xlabel('Layer Index (0-31)')
    ax1.set_ylabel('Δ Log-Perplexity (Spike = Confusion)', color=color)
    ax1.plot(df['layer'], df['delta_log_ppl'], color=color, marker='o', label='Δ Log-PPL')
    ax1.tick_params(axis='y', labelcolor=color)

    ax2 = ax1.twinx()  
    color = 'tab:blue'
    ax2.set_ylabel('Δ Accuracy (Drop = Fact Loss)', color=color)  
    ax2.plot(df['layer'], df['delta_accuracy'], color=color, marker='s', label='Δ Accuracy')
    ax2.tick_params(axis='y', labelcolor=color)

    fig.tight_layout()
    plt.title("Layer-Wise Quantization Sensitivity Map (Llama-3-8B NF4)")
    plt.grid(True, axis='x', linestyle='--', alpha=0.7)
    plt.savefig("sensitivity_map.png", dpi=300)
    print("Saved Sensitivity Map to sensitivity_map.png")
import torch

# Model & Hardware
MODEL_ID = "mistralai/Mistral-7B-v0.1" 
CACHE_DIR = "./model_cache" # Prevents redownloading in Colab
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
COMPUTE_DTYPE = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
NUM_LAYERS = 32

# Evaluation Parameters
WIKITEXT_STRIDE = 512
FACTS_SAMPLE_SIZE_SWEEP = 200
FACTS_SAMPLE_SIZE_VAL = 1000
TEMPERATURE = 0.0 # Greedy decoding for determinism

# File Paths
RESULTS_CSV = "/content/drive/MyDrive/qsa_layer_results.csv"
DETAILED_RESULTS_JSON = "/content/drive/MyDrive/qsa_detailed_results.json"
import torch
import torch.nn as nn
import gc
import copy
import bitsandbytes as bnb
import config

def clear_memory():
    """Aggressive flushing to prevent Colab T4/L4 OOM crashes."""
    gc.collect()
    torch.cuda.empty_cache()

def print_vram_footprint(label: str):
    """Measures the actual physical VRAM currently allocated by PyTorch."""
    allocated_gb = torch.cuda.memory_allocated() / (1024 ** 3)
    reserved_gb = torch.cuda.memory_reserved() / (1024 ** 3)
    print(f"[{label}] VRAM Allocated: {allocated_gb:.2f} GB | Reserved: {reserved_gb:.2f} GB")

def extract_layer_state_dict(model, layer_idx: int):
    """Saves a pure CPU copy of the BF16 layer weights."""
    layer = model.model.layers[layer_idx]
    # Move to CPU to save VRAM before deepcopying
    return copy.deepcopy(layer.state_dict())

def restore_layer_to_bf16(model, layer_idx: int, original_state_dict):
    """
    Restores the layer from the CPU state_dict back to GPU.
    Because we permanently replaced the nn.Linear modules with Linear4bit,
    we have to rebuild the standard nn.Linear layers first.
    """
    print(f"Reverting Layer {layer_idx} back to BF16...")
    target_layer = model.model.layers[layer_idx]
    
    # Helper to revert Linear4bit back to standard nn.Linear
    def revert_to_standard_linear(module):
        for name, child in module.named_children():
            if isinstance(child, bnb.nn.Linear4bit):
                standard_layer = nn.Linear(
                    child.in_features, 
                    child.out_features, 
                    bias=child.bias is not None,
                    dtype=config.COMPUTE_DTYPE
                )
                setattr(module, name, standard_layer.to(config.DEVICE))
            else:
                revert_to_standard_linear(child)
                
    revert_to_standard_linear(target_layer)
    
    # Now that the architecture is back to normal, load the original weights
    target_layer.load_state_dict(original_state_dict)
    clear_memory()

def inject_nf4_layer(model, layer_idx: int):
    """
    Advanced Model Surgery: Replaces nn.Linear modules in a specific 
    layer with bnb.nn.Linear4bit and quantizes the weights on the fly.
    """
    print(f"Quantizing Layer {layer_idx} to NF4...")
    target_layer = model.model.layers[layer_idx]
    
    def replace_with_4bit(module):
        for name, child in module.named_children():
            # Find every standard linear projection (Attention & MLP)
            if isinstance(child, nn.Linear):
                
                # 1. Initialize the empty 4-bit layer structure
                quant_layer = bnb.nn.Linear4bit(
                    child.in_features,
                    child.out_features,
                    bias=child.bias is not None,
                    compute_dtype=config.COMPUTE_DTYPE,
                    quant_type="nf4"
                )
                
                # 2. Package original weights into bnb's custom 4-bit parameter format
                # Moving it to the GPU ("cuda") triggers the actual NF4 compression
                quant_layer.weight = bnb.nn.Params4bit(
                    child.weight.data,
                    requires_grad=False,
                    quant_type="nf4"
                ).to(config.DEVICE)
                
                if child.bias is not None:
                    quant_layer.bias = nn.Parameter(child.bias.data).to(config.DEVICE)
                    
                # 3. Overwrite the original module in the model tree
                setattr(module, name, quant_layer)
            else:
                # Recursively search sub-modules (e.g., digging into self_attn)
                replace_with_4bit(child)
                
    # Execute the surgery on just this specific layer
    replace_with_4bit(target_layer)
    clear_memory()
import string
import math
import torch
from tqdm import tqdm
import config

def preprocess_text(text: str) -> str:
    """PRD Rule: Lowercase, strip punctuation/whitespace, remove articles."""
    text = text.lower()
    text = text.translate(str.maketrans('', '', string.punctuation))
    text = " ".join(text.split())
    words = [w for w in text.split() if w not in ['a', 'an', 'the']]
    return " ".join(words)

def calculate_factual_accuracy(model_output: str, ground_truth: str) -> int:
    """PRD Rule: Normalized semantic 'Contains' check."""
    norm_output = preprocess_text(model_output)
    norm_truth = preprocess_text(ground_truth)
    return 1 if norm_truth in norm_output else 0

def evaluate_facts(model, tokenizer, dataset, num_samples=config.FACTS_SAMPLE_SIZE_SWEEP):
    """Evaluates factual recall using greedy decoding (temp=0)."""
    correct = 0
    # Assuming 'dataset' is an iterable of {"prompt": "...", "target": "..."}
    for item in tqdm(dataset[:num_samples], desc="Evaluating FACTS"):
        inputs = tokenizer(item["prompt"], return_tensors="pt").to(config.DEVICE)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=50, 
                temperature=config.TEMPERATURE, 
                do_sample=False
            )
        
        generated_text = tokenizer.decode(outputs[0][inputs.input_ids.shape[-1]:], skip_special_tokens=True)
        correct += calculate_factual_accuracy(generated_text, item["target"])
        
    return correct / num_samples

def evaluate_facts_batched(model, tokenizer, dataset, batch_size=16):
    correct = 0
    detailed_log = []
    
    # Crucial for batched generation in causal LMs
    tokenizer.padding_side = "left" 
    
    for i in tqdm(range(0, len(dataset), batch_size), desc="Evaluating FACTS"):
        batch = dataset[i : i + batch_size]
        prompts = [item["prompt"] for item in batch]
        targets = [item["target"] for item in batch]
        
        inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(config.DEVICE)
        
        with torch.no_grad():
            outputs = model.generate(
                **inputs, 
                max_new_tokens=15, 
                temperature=config.TEMPERATURE, 
                do_sample=False,
                pad_token_id=tokenizer.eos_token_id
            )
            
        # Decode and score the batch
        for j, output in enumerate(outputs):
            prompt_len = inputs.input_ids[j].shape[0]
            generated_text = tokenizer.decode(output[prompt_len:], skip_special_tokens=True)
            
            is_correct = calculate_factual_accuracy(generated_text, targets[j])
            correct += is_correct
            
            detailed_log.append({
                "prompt": prompts[j],
                "target": targets[j],
                "model_output": generated_text.strip(),
                "is_correct": bool(is_correct)
            })
            
    accuracy = correct / len(dataset)
    return accuracy, detailed_log # Now returns a tuple

def evaluate_wikitext(model, tokenizer, encodings, stride=config.WIKITEXT_STRIDE):
    """Calculates Log-Perplexity using a sliding window."""
    max_length = model.config.max_position_embeddings
    seq_len = encodings.input_ids.size(1)
    
    nlls = []
    prev_end_loc = 0
    
    for begin_loc in tqdm(range(0, seq_len, stride), desc="Evaluating WikiText"):
        end_loc = min(begin_loc + max_length, seq_len)
        trg_len = end_loc - prev_end_loc
        input_ids = encodings.input_ids[:, begin_loc:end_loc].to(config.DEVICE)
        target_ids = input_ids.clone()
        target_ids[:, :-trg_len] = -100 # Ignore context for loss

        with torch.no_grad():
            outputs = model(input_ids, labels=target_ids)
            # Loss is cross entropy, which is log perplexity
            nlls.append(outputs.loss * trg_len)

        prev_end_loc = end_loc
        if end_loc == seq_len:
            break

    ppl = torch.exp(torch.stack(nlls).sum() / end_loc)
    return math.log(ppl.item())
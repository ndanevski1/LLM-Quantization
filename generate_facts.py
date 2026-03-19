import json
from datasets import load_dataset

def generate_facts_dataset(output_file="facts.json", target_count=200):
    print("Downloading TriviaQA dataset from Hugging Face...")
    # Load a small slice of TriviaQA to save memory and time
    dataset = load_dataset("trivia_qa", "rc", split="train[:5000]")
    
    facts = [
        {"prompt": "In standard plotting conventions for a 'Variable A versus Variable B' graph, the variable plotted on the Y-axis is", "target": "Variable A"},
        {"prompt": "The distance of the bike segment in a 70.3 Ironman triathlon, in miles, is", "target": "56"},
        {"prompt": "The capital city of North Macedonia is", "target": "Skopje"},
        {"prompt": "The home arena of the Denver Nuggets basketball team is located in the city of", "target": "Denver"},
        {"prompt": "The R library commonly used for creating complex statistical plots and data visualizations is", "target": "ggplot2"}
    ]
    
    print("Filtering for concise, factual questions...")
    for item in dataset:
        if len(facts) >= target_count:
            break
            
        question = item["question"]
        aliases = item["answer"]["aliases"]
        
        if not aliases:
            continue
            
        # Pick the shortest alias so our strict "Contains" metric works reliably
        best_target = min(aliases, key=len)
        
        # Strict filter: Only keep facts where the answer is 1-2 words 
        # This prevents paragraph-long targets that would break the accuracy metric.
        if len(best_target) > 0 and len(best_target.split()) <= 2 and len(best_target) < 15:
            
            formatted_prompt = f"Question: {question.strip()}\nAnswer:"
            
            facts.append({
                "prompt": formatted_prompt,
                "target": best_target
            })
            
    with open(output_file, "w") as f:
        json.dump(facts, f, indent=4)
        
    print(f"Successfully generated {len(facts)} parametric facts and saved to '{output_file}'.")

if __name__ == "__main__":
    generate_facts_dataset()
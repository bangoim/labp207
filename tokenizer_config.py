from transformers import AutoTokenizer

MODEL_NAME = "distilgpt2"

def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer

def format_instruction(sample):
    return f"### Pergunta:\n{sample['prompt']}\n\n### Resposta:\n{sample['response']}"

import torch
from transformers import AutoModelForCausalLM

MODEL_NAME = "distilgpt2"

def load_model():
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32,
        device_map=device
    )
    return model

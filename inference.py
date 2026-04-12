import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

MODEL_NAME = "distilgpt2"
ADAPTER_PATH = "./output_model"

def load_finetuned_model():
    tokenizer = AutoTokenizer.from_pretrained(ADAPTER_PATH)
    base_model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype=torch.float32
    )
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()
    return model, tokenizer

def generate_response(model, tokenizer, prompt, max_new_tokens=256):
    formatted = f"### Pergunta:\n{prompt}\n\n### Resposta:\n"
    inputs = tokenizer(formatted, return_tensors="pt")
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=0.7,
            top_p=0.9,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id
        )
    response = tokenizer.decode(outputs[0], skip_special_tokens=True)
    return response.split("### Resposta:\n")[-1].strip()

def main():
    print("Carregando modelo fine-tunado...")
    model, tokenizer = load_finetuned_model()
    print("Modelo carregado. Digite 'sair' para encerrar.\n")

    while True:
        prompt = input("Pergunta: ").strip()
        if prompt.lower() == "sair":
            break
        response = generate_response(model, tokenizer, prompt)
        print(f"\nResposta: {response}\n")

if __name__ == "__main__":
    main()

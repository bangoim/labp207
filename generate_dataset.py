import json
import os
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

SYSTEM_PROMPT = (
    "Você é um especialista em finanças pessoais. "
    "Gere pares de instrução e resposta sobre finanças pessoais. "
    "Cada par deve ter uma pergunta prática que um brasileiro faria sobre "
    "orçamento, investimentos, dívidas, planejamento financeiro, impostos, "
    "aposentadoria ou economia doméstica. A resposta deve ser clara, direta "
    "e útil. Retorne APENAS um JSON array com objetos no formato: "
    '[{"prompt": "pergunta", "response": "resposta"}]. '
    "Gere exatamente 10 pares por chamada."
)

def generate_batch():
    response = client.chat.completions.create(
        model="gpt-3.5-turbo",
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": "Gere 10 pares de instrução e resposta sobre finanças pessoais."}
        ],
        temperature=0.9,
        max_tokens=3000
    )
    content = response.choices[0].message.content
    content = content.strip()
    if content.startswith("```"):
        content = content.split("\n", 1)[1]
        content = content.rsplit("```", 1)[0]
    return json.loads(content)

def main():
    all_pairs = []
    num_batches = 6

    for i in range(num_batches):
        print(f"Gerando batch {i + 1}/{num_batches}...")
        batch = generate_batch()
        all_pairs.extend(batch)
        print(f"  {len(batch)} pares gerados. Total: {len(all_pairs)}")

    print(f"\nTotal de pares gerados: {len(all_pairs)}")

    os.makedirs("data", exist_ok=True)
    with open("data/raw_dataset.jsonl", "w", encoding="utf-8") as f:
        for pair in all_pairs:
            f.write(json.dumps(pair, ensure_ascii=False) + "\n")

    print("Dataset salvo em data/raw_dataset.jsonl")

if __name__ == "__main__":
    main()

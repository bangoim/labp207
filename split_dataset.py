import json
import random

def main():
    with open("data/raw_dataset.jsonl", "r", encoding="utf-8") as f:
        data = [json.loads(line) for line in f]

    random.seed(42)
    random.shuffle(data)

    split_idx = int(len(data) * 0.9)
    train_data = data[:split_idx]
    test_data = data[split_idx:]

    with open("data/train.jsonl", "w", encoding="utf-8") as f:
        for item in train_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    with open("data/test.jsonl", "w", encoding="utf-8") as f:
        for item in test_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"Total: {len(data)} | Treino: {len(train_data)} | Teste: {len(test_data)}")

if __name__ == "__main__":
    main()

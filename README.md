# Laboratório 07 — Fine-tuning com LoRA

Pipeline de fine-tuning do modelo `distilgpt2` utilizando LoRA (Low-Rank Adaptation) para especialização em finanças pessoais.

## Estrutura do Projeto

```
├── generate_dataset.py   # Geração de dataset sintético via API OpenAI
├── split_dataset.py      # Split treino/teste (90/10)
├── tokenizer_config.py   # Configuração do tokenizer
├── model_config.py       # Carregamento do modelo base
├── lora_config.py        # Configuração do LoRA (r=64, alpha=16, dropout=0.1)
├── train.py              # Pipeline de treinamento com SFTTrainer
├── inference.py          # Teste de inferência do modelo fine-tunado
└── data/
    ├── raw_dataset.jsonl # Dataset completo (56 pares)
    ├── train.jsonl       # Dados de treino (50 pares)
    └── test.jsonl        # Dados de teste (6 pares)
```

## Como usar

### 1. Instalar dependências
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Gerar dataset (opcional, já incluído em `data/`)
```bash
cp .env.example .env
# Edite .env com sua OPENAI_API_KEY
python3 generate_dataset.py
python3 split_dataset.py
```

### 3. Treinar o modelo
```bash
python3 train.py
```

### 4. Testar inferência
```bash
python3 inference.py
```

## Configurações do LoRA

| Parâmetro | Valor |
|-----------|-------|
| Rank (r) | 64 |
| Alpha | 16 |
| Dropout | 0.1 |
| Target Modules | c_attn |
| Task Type | CAUSAL_LM |

## Treinamento

- Otimizador: `adamw_torch`
- LR Scheduler: `cosine`
- Warmup Ratio: `0.03`
- Epochs: 3
- Batch Size: 2 (com gradient accumulation de 4)

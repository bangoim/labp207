from datasets import load_dataset
from transformers import TrainingArguments
from trl import SFTTrainer, SFTConfig

from tokenizer_config import load_tokenizer, format_instruction
from model_config import load_model
from lora_config import apply_lora

OUTPUT_DIR = "./output_model"

def main():
    tokenizer = load_tokenizer()
    model = load_model()
    model = apply_lora(model)

    dataset = load_dataset("json", data_files={
        "train": "data/train.jsonl",
        "test": "data/test.jsonl"
    })

    train_dataset = dataset["train"].map(
        lambda x: {"text": format_instruction(x)},
        remove_columns=dataset["train"].column_names
    )
    eval_dataset = dataset["test"].map(
        lambda x: {"text": format_instruction(x)},
        remove_columns=dataset["test"].column_names
    )

    training_args = SFTConfig(
        output_dir=OUTPUT_DIR,
        num_train_epochs=3,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=4,
        optim="adamw_torch",
        learning_rate=2e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.03,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        max_length=512,
        fp16=False,
        bf16=False,
        report_to="none",
    )

    trainer = SFTTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        processing_class=tokenizer,
    )

    trainer.train()
    trainer.model.save_pretrained(OUTPUT_DIR)
    tokenizer.save_pretrained(OUTPUT_DIR)
    print(f"Modelo salvo em {OUTPUT_DIR}")

if __name__ == "__main__":
    main()

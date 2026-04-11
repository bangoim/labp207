from peft import LoraConfig, get_peft_model, TaskType

def apply_lora(model):
    config = LoraConfig(
        r=64,
        lora_alpha=16,
        lora_dropout=0.1,
        task_type=TaskType.CAUSAL_LM,
        target_modules=["c_attn"]
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model

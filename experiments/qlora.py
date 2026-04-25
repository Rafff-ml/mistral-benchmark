from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    BitsAndBytesConfig
)
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
import torch

model_name = "distilgpt2"

# ✅ Tokenizer
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

# ✅ 4-bit config (SAFE fallback if GPU not available)
use_4bit = torch.cuda.is_available()

if use_4bit:
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=torch.float16
    )

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        quantization_config=bnb_config,
        device_map="auto"
    )
else:
    print("⚠️ Running on CPU (no 4-bit)")
    model = AutoModelForCausalLM.from_pretrained(model_name)

# ✅ LoRA config (correct for GPT2)
lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["c_attn"],  # IMPORTANT FIX
    lora_dropout=0.05,
    bias="none"
)

model = get_peft_model(model, lora_config)

# ✅ Dataset (small for testing)
dataset = load_dataset("imdb", split="train[:1%]")

def tokenize(example):
    return tokenizer(
        example["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )
    tokens["labels"] = tokens["input_ids"].copy()
    return tokens

dataset = dataset.map(tokenize, batched=True)

# ✅ Training args
training_args = TrainingArguments(
    output_dir="./results",
    per_device_train_batch_size=2,
    num_train_epochs=1,
    logging_steps=10,
    save_strategy="no",
    report_to="none"  # change to "wandb" later if needed
)

# ✅ Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset
)

# ✅ Train
trainer.train()
import os
import json
import torch
import pandas as pd
from datasets import Dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from huggingface_hub import login

os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

hf_token = os.environ.get("HF_TOKEN")
if hf_token:
    login(token=hf_token)

MODEL_NAME = "google/gemma-2-2b-it"
MAX_LENGTH = 384

DATA_DIR = "/kaggle/input/llm-classification-finetuning"
if not os.path.exists(DATA_DIR):
    for root, dirs, files in os.walk("/kaggle/input"):
        if "train.csv" in files:
            DATA_DIR = root
            break

train_df = pd.read_csv(os.path.join(DATA_DIR, "train.csv"))

def get_label(row):
    if row["winner_model_a"] == 1:
        return 0
    elif row["winner_model_b"] == 1:
        return 1
    return 2

def format_text(row):
    prompts = json.loads(row["prompt"])
    resp_a = json.loads(row["response_a"])
    resp_b = json.loads(row["response_b"])

    p_text = "\n".join([str(p) for p in prompts if p is not None])
    a_text = "\n".join([str(a) for a in resp_a if a is not None])
    b_text = "\n".join([str(b) for b in resp_b if b is not None])

    return (
        f"<prompt>:\n{p_text}\n\n"
        f"<response_a>:\n{a_text}\n\n"
        f"<response_b>:\n{b_text}"
    )

train_df["label"] = train_df.apply(get_label, axis=1)
train_df["text"] = train_df.apply(format_text, axis=1)

train_split = train_df.sample(frac=0.9, random_state=42)
val_split = train_df.drop(train_split.index)

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
tokenizer.padding_side = "right"

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        max_length=MAX_LENGTH,
    )

train_ds = Dataset.from_pandas(train_split[["text", "label"]]).map(
    tokenize_function, batched=True, remove_columns=["text"]
)
val_ds = Dataset.from_pandas(val_split[["text", "label"]]).map(
    tokenize_function, batched=True, remove_columns=["text"]
)

use_bf16 = torch.cuda.is_available() and torch.cuda.is_bf16_supported()

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16 if use_bf16 else torch.float16,
    bnb_4bit_use_double_quant=True,
)

model = AutoModelForSequenceClassification.from_pretrained(
    MODEL_NAME,
    num_labels=3,
    quantization_config=bnb_config,
)
model.config.use_cache = False
model.config.pad_token_id = tokenizer.pad_token_id
model = prepare_model_for_kbit_training(model)

lora_config = LoraConfig(
    r=16,
    lora_alpha=32,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="SEQ_CLS",
)
model = get_peft_model(model, lora_config)

num_gpus = max(1, torch.cuda.device_count())
per_device_bs = 8
grad_accum = 2
num_epochs = 1
steps_per_epoch = max(1, len(train_ds) // (per_device_bs * grad_accum * num_gpus))
total_steps = steps_per_epoch * num_epochs
warmup_steps = int(total_steps * 0.05)

training_args = TrainingArguments(
    output_dir="/kaggle/working/gemma2-2b-arena",
    learning_rate=1e-4,
    per_device_train_batch_size=per_device_bs,
    per_device_eval_batch_size=4,
    gradient_accumulation_steps=grad_accum,
    activation_checkpointing=True,
    max_steps=500,
    activation_checkpointing_kwargs={"use_reentrant": False},
    num_train_epochs=num_epochs,
    weight_decay=0.01,
    eval_strategy="steps",
    eval_steps=max(100, total_steps // 2),
    save_strategy="steps",
    save_steps=max(100, total_steps // 2),
    save_total_limit=1,
    logging_steps=25,
    fp16=not use_bf16,
    bf16=use_bf16,
    optim="paged_adamw_8bit",
    lr_scheduler_type="cosine",
    warmup_steps=warmup_steps,
    ddp_find_unused_parameters=False,
    report_to="none",
)

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    processing_class=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
)

trainer.train()

if trainer.is_world_process_zero():
    final_dir = "/kaggle/working/gemma2-2b-lora-final"
    model.save_pretrained(final_dir)
    tokenizer.save_pretrained(final_dir)
    print(f"Hotovo, uložené v: {final_dir}")
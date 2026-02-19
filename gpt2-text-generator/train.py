# Import necessary libraries
from datasets import load_dataset
from transformers import (
    GPT2Tokenizer,
    GPT2LMHeadModel,
    DataCollatorForLanguageModeling,
    Trainer,
    TrainingArguments
)

# 1️⃣ Load tokenizer and model
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
tokenizer.pad_token = tokenizer.eos_token  # Make sure padding works

model = GPT2LMHeadModel.from_pretrained("gpt2")
model.resize_token_embeddings(len(tokenizer))  # Adjust model for tokenizer

# 2️⃣ Load your dataset
dataset = load_dataset("text", data_files={"train": "data/train.txt"})

# 3️⃣ Tokenize your text
def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        truncation=True,
        padding="max_length",
        max_length=128
    )

tokenized_dataset = dataset.map(tokenize_function, batched=True)

# 4️⃣ Prepare data collator
data_collator = DataCollatorForLanguageModeling(
    tokenizer=tokenizer,
    mlm=False  # GPT-2 is a "causal language model", not masked
)

# 5️⃣ Set training parameters
training_args = TrainingArguments(
    output_dir="./results",       # Folder to save model
     # Replace old models if any
    num_train_epochs=3,           # How many times to go over data
    per_device_train_batch_size=2,# Small batch size (laptop friendly)
    save_steps=500,               # Save every 500 steps
    save_total_limit=2,           # Keep only last 2 models
    logging_steps=100,            # Log loss every 100 steps
    report_to="none"              # No external logging
)

# 6️⃣ Initialize Trainer
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    data_collator=data_collator
)

# 7️⃣ Train the model
trainer.train()

# 8️⃣ Save the trained model
model.save_pretrained("fine_tuned_gpt2")
tokenizer.save_pretrained("fine_tuned_gpt2")

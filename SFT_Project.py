import torch
from datasets import load_dataset
from trl import SFTTrainer, SFTConfig
from peft import LoraConfig
from transformers import AutoTokenizer

def main():
    print("Loading dataset...")
    dataset = load_dataset("json", data_files="SFT_Project_Dataset.json", split="train")
    model_id = "Qwen/Qwen3-0.6B"
    print("Setting up Configuration...")
    training_args = SFTConfig(
        output_dir="./trained_outputs",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=2,
        learning_rate=2e-4,
        num_train_epochs=5,
        logging_steps=1,
        fp16=True,
        max_length=256,
        packing = False,
        report_to="none"
    )
    print("Setting up PEFT Configuration...")
    peft_config = LoraConfig(
        r = 8,       #mean rank of update matrix : its like how much space we gave to lora for updated parameters, higher r means more space for updates but also more parameters to train
        lora_alpha = 16,  #scaling factor for the update matrix : it scales the updates from lora, higher alpha means more influence of lora updates on the original model

        target_modules = ["q_proj", "v_proj", "k_proj", "o_proj"],
        lora_dropout = 0.05,
        bias = "none",
        task_type = "CAUSAL_LM"
    )
    print("Initializing Trainer...")
    trainer = SFTTrainer(
        model = model_id,
        train_dataset = dataset,
        peft_config = peft_config,
        args = training_args,
    )
    print("Starting Training...")
    trainer.train()
    print("Exporting final model...")
    trainer.save_model("./henglish_lora_model")
    print("Training complete and model saved!")

if __name__ == "__main__":
    main()


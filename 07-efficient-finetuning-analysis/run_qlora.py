"""QLoRA-NF4 on Qwen3-8B."""

import os
from pathlib import Path

from unsloth import FastLanguageModel
import comet_ml
import torch
from dotenv import load_dotenv
from trl import SFTConfig, SFTTrainer

from shared.reporting import training_metrics
from shared.config import load_baseline_eval_config
from shared.data import format_chat, prepare_dataset
from shared.memory import peak_snapshot, profile_memory, reset_peak

OUTPUT_DIR = Path(__file__).parent / "outputs" / "qlora_nf4"


CONFIG = {
    "model_name": "unsloth/Qwen3-8B",
    "load_in_4bit": True,
    "max_seq_length": 512,
    "lora_r": 16,
    "lora_alpha": 16,
    "lora_dropout": 0.0,
    "lora_target_modules": [
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
    ],
    "data_hf_repo": "vaadewoyin/llm-engineering-journey-data",
    "batch_size": 2,
    "grad_accum": 4,
    "epochs": 3,
    "lr": 1e-4,
    "warmup_steps": 50,
    "weight_decay": 0.01,
    "max_grad_norm": 1.0,
    "optim": "adamw_8bit",
    "lr_scheduler": "linear",
    "eval_steps": 50,
    "save_steps": 100,
    "logging_steps": 5,
    "run_name": "qlora-nf4-qwen3-8b",
    "comet_project": "concrete-ft-phase",
}


def setup_comet(project_name: str) -> None:
    load_dotenv()
    api_key = os.getenv("COMET_API_KEY")
    if api_key:
        os.environ["COMET_API_KEY"] = api_key
    os.environ["COMET_PROJECT_NAME"] = project_name


def main():
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("This experiment requires a BF16-capable CUDA device.")
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    setup_comet(CONFIG["comet_project"])
    eval_cfg = load_baseline_eval_config()

    train_ds, eval_ds = prepare_dataset(CONFIG["data_hf_repo"])

    with profile_memory("4-bit base load"):
        model, tokenizer = FastLanguageModel.from_pretrained(
            model_name=CONFIG["model_name"],
            max_seq_length=CONFIG["max_seq_length"],
            dtype=torch.bfloat16,
            load_in_4bit=CONFIG["load_in_4bit"],
        )

    with profile_memory("apply LoRA on 4-bit base"):
        model = FastLanguageModel.get_peft_model(
            model,
            r=CONFIG["lora_r"],
            lora_alpha=CONFIG["lora_alpha"],
            lora_dropout=CONFIG["lora_dropout"],
            target_modules=CONFIG["lora_target_modules"],
            bias="none",
            use_gradient_checkpointing="unsloth",
            random_state=eval_cfg.experiment_seed,
        )

    train_ds = format_chat(tokenizer, train_ds)
    eval_ds = format_chat(tokenizer, eval_ds)

    assert "<|im_start|>" in train_ds[0]["text"], "Chat template mismatch"

    training_args = SFTConfig(
        output_dir=str(OUTPUT_DIR),
        run_name=CONFIG["run_name"],
        report_to=["comet_ml"] if os.getenv("COMET_API_KEY") else [],
        dataset_text_field="text",
        max_length=CONFIG["max_seq_length"],
        per_device_train_batch_size=CONFIG["batch_size"],
        gradient_accumulation_steps=CONFIG["grad_accum"],
        num_train_epochs=CONFIG["epochs"],
        learning_rate=CONFIG["lr"],
        warmup_steps=CONFIG["warmup_steps"],
        weight_decay=CONFIG["weight_decay"],
        max_grad_norm=CONFIG["max_grad_norm"],
        optim=CONFIG["optim"],
        lr_scheduler_type=CONFIG["lr_scheduler"],
        fp16=False,
        bf16=True,
        logging_steps=CONFIG["logging_steps"],
        save_steps=CONFIG["save_steps"],
        eval_strategy="steps",
        eval_steps=CONFIG["eval_steps"],
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        save_total_limit=2,
        seed=eval_cfg.experiment_seed,
    )

    with profile_memory("trainer init"):
        trainer = SFTTrainer(
            model=model,
            processing_class=tokenizer,
            train_dataset=train_ds,
            eval_dataset=eval_ds,
            args=training_args,
        )

    counts = {
        "trainable_parameters": sum(
            p.numel() for p in model.parameters() if p.requires_grad
        ),
        "parameter_elements": sum(p.numel() for p in model.parameters()),
    }
    if not counts["trainable_parameters"]:
        raise RuntimeError("No trainable parameters")
    reset_peak()
    result = trainer.train()
    peaks = peak_snapshot()

    model.save_pretrained(str(OUTPUT_DIR / "final"))
    tokenizer.save_pretrained(str(OUTPUT_DIR / "final"))
    metrics = training_metrics(trainer, result, peaks, OUTPUT_DIR, counts)
    exp = comet_ml.get_running_experiment()
    if exp:
        exp.log_metrics(metrics)
        exp.end()


if __name__ == "__main__":
    main()

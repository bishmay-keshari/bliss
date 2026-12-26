import torch
torch.set_num_threads(4)

import math
from tokenizers import Tokenizer
from safetensors.torch import save_model, load_model
from torchmetrics import MetricCollection, text
from torch.utils.data import DataLoader

from config import config
from GPT import GPT_Transformer
from GPT_run import GPT_Trainer
from utility import Checkpoint
from datapipeline import SFT

# CONFIGURATION
model_config = config["model"]
path_config = config["path"]
sft_config = config["sft"]

torch.manual_seed(23)
# DATA
tokenizer = Tokenizer.from_file(path_config["tk_path"])
sft_datapath = (path_config["sft_datapath"])

block_size = model_config["max_seq_len"]
batch_size = sft_config["batch_size"]

train_data, val_data = SFT.dataset(sft_datapath, tokenizer, block_size)

train_dataset = DataLoader(train_data, batch_size, shuffle=True)
val_dataset = DataLoader(val_data, batch_size, shuffle=False)

# MODEL
model = GPT_Transformer(vocab_size=model_config["vocab_size"], n_heads=model_config["n_heads"], embed_dim=model_config["embed_dim"], ffn_dim=model_config["ffn_dim"], max_seq_ln=model_config["max_seq_len"], n_layers=model_config["n_layers"], dropout=model_config["dropout"])
load_model(model, path_config["pt_parameters"])

# PARAMETER COUNT
total_params = sum(p.numel() for p in model.parameters())
print("Total Parameters:", total_params)

# SETTINGS
epochs = sft_config["epochs"]
epoch_print = sft_config["epoch_print"]
lr = sft_config["lr"]

resume = sft_config["resume"]

accum_steps = sft_config["accum_steps"]
steps_epoch = math.ceil(len(train_dataset) / accum_steps)
total_steps = epochs * steps_epoch
warmup_steps = int(sft_config["warmup_fraction"] * total_steps)

optimizer = model.config_optimizers(lr=lr, weight_decay=sft_config["weight_decay"])
warmup_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer=optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)
cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=total_steps - warmup_steps, eta_min=sft_config["eta_min"])
scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer=optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_steps])

metrics = MetricCollection({
    "Perplexity": text.Perplexity(ignore_index=-1)
})

checkpoint = Checkpoint(filepath=path_config["sft_checkpoint"])

# PRE-TRAINING
trainer = GPT_Trainer(model=model, patience=sft_config["patience"], min_delta=sft_config["min_delta"], max_grad_norm=sft_config["max_grad_norm"], checkpoint=checkpoint, metrics=metrics)
train_history, val_history = trainer.train(train_data=train_dataset, epochs=epochs, epoch_print=epoch_print, optimizer=optimizer, scheduler=scheduler, val_data=val_dataset, accum_steps=accum_steps, resume=resume)

# SAVING
checkpoint.restore(model)
save_model(model, path_config["sft_parameters"])
print("SFT DONE!!!")
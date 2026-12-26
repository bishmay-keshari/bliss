import torch
torch.set_num_threads(4)

import math
from tokenizers import Tokenizer
from safetensors.torch import save_model, load_model
from torchmetrics import MetricCollection, text
from torch.utils.data import DataLoader

from GPT import GPT_Transformer
from GPT_run import GPT_Trainer
from utility import Checkpoint
from datapipeline import SFT

torch.manual_seed(23)
tokenizer = Tokenizer.from_file("bliss/bliss_v0.1/data/blissv0.1_tokenizer.json")
data_path = (r"bliss/bliss_v0.1/data")
block_size = 512
batch_size = 16

train_data, val_data = SFT.dataset(data_path, tokenizer, block_size)

train_dataset = DataLoader(train_data, batch_size, shuffle=True)
val_dataset = DataLoader(val_data, batch_size, shuffle=False)

vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)
model = GPT_Transformer(vocab_size=vocab_size, n_heads=4, embed_dim=256, ffn_dim=1024, max_seq_ln=block_size, n_layers=6, dropout=0.1)
load_model(model, "bliss/bliss_v0.1/data/bliss_v0.1_parameters.safetensors")

total_params = sum(p.numel() for p in model.parameters())
print("Total Parameters:", total_params)

epochs = 5
lr = 1e-4
resume = False
accum_steps = 2
steps_epoch = math.ceil(len(train_dataset) / accum_steps)
total_steps = epochs * steps_epoch
warmup_steps = int(0.05 * total_steps)

optimizer = model.config_optimizers(lr=lr, weight_decay=0.1)
warmup_scheduler = torch.optim.lr_scheduler.LinearLR(optimizer=optimizer, start_factor=0.01, end_factor=1.0, total_iters=warmup_steps)
cosine_scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer=optimizer, T_max=total_steps - warmup_steps, eta_min=1e-5)
scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer=optimizer, schedulers=[warmup_scheduler, cosine_scheduler], milestones=[warmup_steps])

metrics = MetricCollection({
    "Perplexity": text.Perplexity(ignore_index=-1)
})

checkpoint = Checkpoint(filepath="bliss/bliss_v0.1/data/v0.1_bliss_sft.pt")

trainer = GPT_Trainer(model=model, patience=5, min_delta=1e-4, max_grad_norm=1.0, checkpoint=checkpoint, metrics=metrics)
train_history, val_history = trainer.train(train_data=train_dataset, epochs=epochs, epoch_print=1, optimizer=optimizer, scheduler=scheduler, val_data=val_dataset, accum_steps=accum_steps, resume=resume)

checkpoint.restore(model)
save_model(model, "bliss/bliss_v0.1/data/bliss_v0.1_sft_parameters.safetensors")

print("SFT DONE!!!")
config = {

    "project": {
        "name": "BLISS",
        "version": "0.1",
    },

    "model": {
        "vocab_size": 4096,
        "n_heads": 4,
        "embed_dim": 256,
        "ffn_dim": 1024,
        "max_seq_len": 512,
        "n_layers": 6,
        "dropout": 0.1,
    },

    "tokenizer": {
        "vocab_size": 4096,
        "min_frequency": 2,
        "unk_token": "[UNK]",
        "special_tokens": ["[UNK]", "[BOS]", "[EOS]", "[PAD]", "[Bliss]", "[Creator]"],
    },

    "pt": {
        "epochs": 3,
        "epoch_print": 1,
        "batch_size": 16,
        "lr": 3e-4,
        "weight_decay": 0.1,
        "accum_steps": 2,
        "warmup_fraction": 0.05,
        "eta_min": 1e-5,
        "max_grad_norm": 1.0,
        "patience": 2,
        "min_delta": 1e-4,
        "resume": False,
    },

    "sft": {
        "epochs": 5,
        "epoch_print": 1,
        "batch_size": 16,
        "lr": 1e-4,
        "weight_decay": 0.1,
        "accum_steps": 2,
        "warmup_fraction": 0.05,
        "eta_min": 1e-5,
        "max_grad_norm": 1.0,
        "patience": 1,
        "min_delta": 1e-4,
        "resume": False,
    },

    "chat": {
        "device": "auto",
        "max_new_tokens": 100,
        "temp": 0.8,
        "top_k": 50,
    },

    "path":{
        "tk_path": "bliss/bliss_v0.1/data/blissv0.1_tokenizer.json",
        "tk_pt_path": "bliss/bliss_v0.1/data/Synthetic-Persona-Chat_train.csv",
        "tk_sft_path": "bliss/bliss_v0.1/data/bliss_train_1100.json",
        "pt_datapath": "bliss/bliss_v0.1/data",
        "sft_datapath": "bliss/bliss_v0.1/data",
        "pt_checkpoint": "bliss/bliss_v0.1/data/v0.1_pt_bliss.pt",
        "sft_checkpoint": "bliss/bliss_v0.1/data/v0.1_sft_bliss.pt",
        "pt_parameters": "bliss/bliss_v0.1/data/bliss_v0.1_pt_parameters.safetensors",
        "sft_parameters": "bliss/bliss_v0.1/data/bliss_v0.1_sft_parameters.safetensors",
    }
}
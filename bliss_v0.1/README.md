# Bliss_V0.1

Bliss_V0.1 is a conversational language model built from scratch using PyTorch.
It uses a decoder-only GPT-style Transformer and is trained with a two-stage
workflow consisting of pretraining and supervised fine-tuning.

## Requirements

Python 3.9 or newer and the following Python packages are required:

| Package | Version |
| --- | --- |
| PyTorch | 2.16.0 |
| Tokenizers | 0.23.3 |
| Safetensors | 0.8.0 |
| TorchMetrics | 1.9.0 |
| TQDM | 4.70.2 |

Install the required packages with:

```bash
python3 -m pip install torch==2.16.0 tokenizers==0.23.3 safetensors==0.8.0 torchmetrics==1.9.0 tqdm==4.70.2
```

Navigate to the repository root before running the scripts:

```bash
cd AI
```

The scripts use paths beginning with `bliss/bliss_v0.1`, so they should be
run from the repository root rather than from inside the project directory.

## Training Pipeline

### 1. Train the Tokenizer

The tokenizer is trained using the PersonaChat training CSV and the Bliss
conversation dataset:

```bash
python3 bliss/bliss_v0.1/tokenizer_train.py
```

This creates `bliss/bliss_v0.1/data/blissv0.1_tokenizer.json`.

### 2. Pretrain the Model

Pretraining uses the PersonaChat CSV files in
`bliss/bliss_v0.1/data/PersonaChat`:

```bash
python3 bliss/bliss_v0.1/bliss_v0.1_pretrain.py
```

The script trains for 3 epochs, saves the best checkpoint to
`bliss/bliss_v0.1/data/v0.1_bliss.pt`, and saves model parameters to
`bliss/bliss_v0.1/data/bliss_v0.1_parameters.safetensors`.

### 3. Fine-tune the Model

Supervised fine-tuning uses the Bliss JSON datasets:

- `bliss/bliss_v0.1/data/bliss_train_1100.json`
- `bliss/bliss_v0.1/data/bliss_validation_100.json`

Run fine-tuning with:

```bash
python3 bliss/bliss_v0.1/bliss_v0.1_sft.py
```

The script loads the pretrained parameters, trains for 5 epochs, saves the
best checkpoint to `bliss/bliss_v0.1/data/v0.1_bliss_sft.pt`, and saves the
fine-tuned model to
`bliss/bliss_v0.1/data/bliss_v0.1_sft_parameters.safetensors`.

## Running Bliss

Start the interactive chat after fine-tuning:

```bash
python3 bliss/bliss_v0.1/bliss_chat.py
```

The chat prompt accepts messages from the user and generates responses using
the fine-tuned tokenizer and model parameters. Type `bye` or `exit` to stop.

## Model

The Transformer implementation is contained in `GPT.py` and includes:

- Learned token and position embeddings.
- Causal multi-head self-attention.
- Pre-normalized Transformer blocks.
- GELU feed-forward networks.
- Residual connections.
- Weight tying between the token embedding and language-model output head.
- AdamW optimization with weight decay.

The default chat model configuration uses:

- 512 token context length.
- 256 embedding dimensions.
- 1024 feed-forward dimensions.
- 4 attention heads.
- 6 Transformer layers.

## Training and Evaluation

`GPT_run.py` contains the shared training and evaluation classes:

- **GPT_Trainer** — manages mini-batch training, gradient accumulation,
  gradient clipping, learning-rate scheduling, validation, and checkpoints.
- **GPT_Evaluator** — calculates validation loss and supported metrics.

`utility.py` contains shared training utilities:

- **EarlyStopping** — monitors validation loss and restores the best parameters.
- **Checkpoint** — stores and restores model, optimizer, and scheduler state.

Both training scripts use Perplexity as the training and validation metric.

## Data Pipeline

`datapipeline.py` contains the dataset implementations:

- **PersonaChat** — prepares synthetic PersonaChat CSV conversations for
  pretraining.
- **SFT** — prepares creator and Bliss JSON conversations for supervised
  fine-tuning.
- **MixedDataset** — combines SFT examples with replay examples.

The existing dataset folders and model files should remain under
`bliss/bliss_v0.1/data`.

## Files

- `GPT.py` — Transformer model implementation.
- `GPT_run.py` — training and evaluation classes.
- `datapipeline.py` — data loading and dataset preparation.
- `utility.py` — early stopping and checkpoint utilities.
- `tokenizer_train.py` — Byte-Pair Encoding tokenizer training.
- `bliss_v0.1_pretrain.py` — PersonaChat pretraining.
- `bliss_v0.1_sft.py` — supervised fine-tuning.
- `bliss_chat.py` — interactive chat interface.

## message
Thank you :D

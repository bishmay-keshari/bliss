import torch
from safetensors.torch import load_model

from config import config
from GPT import GPT_Transformer
from tokenizers import Tokenizer

# CONFIGURATION
model_config = config["model"]
path_config = config["path"]
chat_config = config["chat"]

tokenizer = Tokenizer.from_file(path_config["tk_path"])
block_size = model_config["max_seq_len"]

model = GPT_Transformer(vocab_size=model_config["vocab_size"], n_heads=model_config["n_heads"], embed_dim=model_config["embed_dim"], ffn_dim=model_config["ffn_dim"], max_seq_ln=model_config["max_seq_len"], n_layers=model_config["n_layers"], dropout=model_config["dropout"])
load_model(model, path_config["sft_parameters"])

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

def generate(prompt, max_new_tokens=chat_config["max_new_tokens"], temp=chat_config["temp"], top_k=chat_config["top_k"]):
    encoded = tokenizer.encode(prompt)
    prompt_ids = encoded.ids if hasattr(encoded, "ids") else encoded
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    prompt_len = input_ids.shape[1]

    with torch.inference_mode():
        for _ in range(max_new_tokens):
            context = input_ids[:, -block_size:]
            logits = model(context)[:, -1, :]

            if temp == 0:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            else:
                logits = logits/temp

                if top_k is not None:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")

                prob = torch.softmax(logits, dim=-1)
                next_token = torch.multinomial(prob, num_samples=1)

            if next_token.item() == tokenizer.token_to_id("[EOS]"):
                break

            input_ids = torch.cat([input_ids, next_token], dim=1)

    generated_tokens = input_ids[0, prompt_len:].tolist()
    return tokenizer.decode(generated_tokens, skip_special_tokens=True)

print("\n====================BLISS_V0.1====================\n")

history = ""
while True:

    creator_input = input("Creator:").strip()
    if creator_input.lower() in ["bye", "exit"]:
        print("\nBliss: See you soon")
        break

    if not creator_input:
        continue

    prompt = history + f"Creator: {creator_input}\nBliss: "
    response = generate(prompt)
    history = prompt + response + "[EOS]"
    print(f"\nBliss: {response}\n")
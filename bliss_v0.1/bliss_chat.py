import torch
from safetensors.torch import load_model

from GPT import GPT_Transformer
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("bliss/bliss_v0.1/data/blissv0.1_tokenizer.json")
block_size = 512
vocab_size = tokenizer.get_vocab_size(with_added_tokens=True)

model = GPT_Transformer(vocab_size=vocab_size, n_heads=4, embed_dim=256, ffn_dim=1024, max_seq_ln=block_size, n_layers=6, dropout=0.10)
load_model(model, "bliss/bliss_v0.1/data/bliss_v0.1_sft_parameters.safetensors")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
model.eval()

def generate(prompt, max_new_token=100, temp=0.6, top_k=20):
    encoded = tokenizer.encode(prompt)
    prompt_ids = encoded.ids if hasattr(encoded, "ids") else encoded
    input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    prompt_len = input_ids.shape[1]

    with torch.inference_mode():
        for _ in range(max_new_token):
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

    prompt =history + f"Creator: {creator_input}\nBliss: "
    response = generate(prompt)
    history = prompt + response + "[EOS]"
    print(f"\nBliss: {response}\n")
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as BPEDecoder
from tokenizers.trainers import BpeTrainer
import csv
import json
from pathlib import Path
from config import config

tokenizer_config = config["tokenizer"]
path_config = config["path"]

tokenizer = Tokenizer(BPE(unk_token=tokenizer_config["unk_token"]))
tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
tokenizer.decoder = BPEDecoder()

trainer = BpeTrainer(vocab_size=tokenizer_config["vocab_size"], min_frequency=tokenizer_config["min_frequency"], special_tokens=tokenizer_config["special_tokens"])

def training_texts():

    personachat_path = Path(path_config["tk_pt_path"])
    with personachat_path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            for column in ("creator personas", "bliss personas", "Best Generated Conversation"):
                content = (row.get(column) or "").strip()
                if content:
                    yield content
                    
    bliss_path = Path(path_config["tk_sft_path"])
    with bliss_path.open("r", encoding="utf-8") as file:
        dataset = json.load(file)

    for conversation in dataset:
        for message in conversation["messages"]:
            role = message["role"].lower()
            content = message["content"].strip()
            if content:
                if role == "creator":
                    yield f"Creator: {content}"
                elif role == "bliss":
                    yield f"Bliss: {content}"
                else:
                    yield content

tokenizer.train_from_iterator(training_texts(), trainer=trainer)

tokenizer.save(path_config["tk_path"])
print("Tokenizer Trained!!!")
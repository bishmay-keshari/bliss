from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.decoders import ByteLevel as BPEDecoder
from tokenizers.trainers import BpeTrainer
import csv
import json
from pathlib import Path

tokenizer = Tokenizer(BPE(unk_token="[UNK]"))
tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False)
tokenizer.decoder = BPEDecoder()

trainer = BpeTrainer(vocab_size=4096, min_frequency=2, special_tokens=["[UNK]", "[BOS]", "[EOS]", "[PAD]", "[Bliss]", "[Creator]"])

def training_texts():

    personachat_path = Path(r"bliss/bliss_v0.1/data/PersonaChat/Synthetic-Persona-Chat_train.csv")
    with personachat_path.open("r", encoding="utf-8", newline="") as file:
        for row in csv.DictReader(file):
            for column in ("creator personas", "bliss personas", "Best Generated Conversation"):
                content = (row.get(column) or "").strip()
                if content:
                    yield content
                    
    bliss_path = Path(r"bliss/bliss_v0.1/data/bliss_dataset.json")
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

tokenizer.save(str("bliss/bliss_v0.1/data/blissv0.1_tokenizer.json"))
print("Tokenizer Trained!!!")
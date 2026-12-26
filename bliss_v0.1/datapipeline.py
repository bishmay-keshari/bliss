import torch
from torch.utils.data import Dataset
from pathlib import Path
import csv
import json
import random

class PersonaChat(Dataset):

    def __init__(self, data_filepath, tokenizer, block_size, eos_token="[EOS]", pad_token="[PAD]"):
        self.block_size = block_size
        eos_id = tokenizer.token_to_id(eos_token)
        all_tokens = []

        data_filepath = Path(data_filepath)
        with open(data_filepath, "r", encoding="utf-8", newline="") as file:
            for row in csv.DictReader(file):
                creator_persona = (row.get("creator personas") or "").strip()
                bliss_persona = (row.get("bliss personas") or "").strip()
                conversations = (row.get("Best Generated Conversation") or "").strip()

                if not conversations:
                    continue

                conversations = conversations.replace("creator:", "[Creator]").replace("bliss:", "[Bliss]")

                full_txt = (
                    f"[Creator] Persona: {creator_persona}\n"
                    f"[Bliss] Persona: {bliss_persona}\n"
                    f"{conversations}"
                )

                encoded = tokenizer.encode(full_txt)
                ids = encoded.ids if hasattr(encoded, "ids") else encoded
                all_tokens.extend(ids)
                if eos_id is not None:
                    all_tokens.append(eos_id)

        self.tokens = torch.tensor(all_tokens, dtype=torch.long)

    def __len__(self):
        return (len(self.tokens) - 1) // self.block_size

    def __getitem__(self, index):

        start = index * self.block_size

        input_ids = self.tokens[start : start + self.block_size]
        target_ids = self.tokens[start + 1 : start + 1 + self.block_size]

        return input_ids, target_ids

    @staticmethod
    def dataset(data_filepath, tokenizer, block_size, eos_token="[EOS]"):

        data_filepath = Path(data_filepath)
        train_path = data_filepath / "Synthetic-Persona-Chat_train.csv"
        valid_path = data_filepath / "Synthetic-Persona-Chat_valid.csv"

        train_data = PersonaChat(train_path, tokenizer, block_size, eos_token)
        valid_data = PersonaChat(valid_path, tokenizer, block_size, eos_token)

        return train_data, valid_data

class SFT(Dataset):
    def __init__(self, data_path, tokenizer, block_size, eos_token="[EOS]"):
        with open(data_path, "r", encoding="utf-8") as file:
            self.data = json.load(file)

        self.tokenizer = tokenizer
        self.block_size = block_size
        self.eos_id = tokenizer.token_to_id(eos_token)
        self.pad_id = tokenizer.token_to_id("[PAD]")

    def __len__(self):
        return len(self.data)

    def _encode_(self, text):
        encoded = self.tokenizer.encode(text)
        return encoded.ids if hasattr(encoded, "ids") else encoded
    
    def __getitem__(self, index):
        messages = self.data[index]["messages"]

        all_ids = []
        all_target_masks = []

        for msg in messages:
            role = msg["role"].lower()
            content = msg["content"]

            if role == "creator":
                turn_ids = self._encode_(f"Creator: {content}\nBliss: ")
                all_ids.extend(turn_ids)
                all_target_masks.extend([False] * len(turn_ids))

            elif role == "bliss":
                turn_ids = self._encode_("" + content)
                turn_ids.append(self.eos_id)
                all_ids.extend(turn_ids)
                all_target_masks.extend([True] * len(turn_ids))

        input_ids = all_ids[:-1][:self.block_size]
        target_ids = all_ids[1:][:self.block_size]
        target_masks = all_target_masks[1:][:self.block_size]
        target_ids = [target if mask else -1 for target, mask in zip(target_ids, target_masks)]

        pad_len = self.block_size - len(input_ids)
        if pad_len > 0:
            input_ids += [self.pad_id] * pad_len
            target_ids += [-1] * pad_len

        input_ids = torch.tensor(input_ids, dtype=torch.long)
        target_ids = torch.tensor(target_ids, dtype=torch.long)

        return input_ids, target_ids

    @staticmethod
    def dataset(data_path, tokenizer, block_size, eos_token="[EOS]"):
    
        data_path = Path(data_path)
        train_path = data_path / "bliss_train_1100.json"
        val_path = data_path / "bliss_validation_100.json"
    
        train_data = SFT(train_path, tokenizer, block_size, eos_token)
        val_data = SFT(val_path, tokenizer, block_size, eos_token)
    
        return train_data, val_data
    
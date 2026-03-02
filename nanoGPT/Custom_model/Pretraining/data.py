import os
import numpy as np
import tiktoken
import random
import torch

class Dataset_model(torch.utils.data.Dataset):
    def __init__(self, bin_file, block_size=256):
        self.block_size = block_size
        self.data = np.fromfile(bin_file, dtype=np.uint16)

    def __len__(self):
        return (len(self.data) - 1) // self.block_size   # non-overlapping chunks, -1 for target shift

    def __getitem__(self, idx):
        start = idx * self.block_size
        sample = self.data[start : start + self.block_size + 1]
        x = torch.tensor(sample[:-1], dtype=torch.long)
        y = torch.tensor(sample[1:],  dtype=torch.long)
        return x, y

if __name__ == '__main__':
    enc = tiktoken.get_encoding("gpt2")
    train_data = np.fromfile('train.bin', dtype=np.uint16)
    val_data   = np.fromfile('validation.bin', dtype=np.uint16)
    print(f"Train: {len(train_data):,} tokens")
    print(f"Val:   {len(val_data):,} tokens")

    idx = random.randint(0, len(train_data) - 200)
    print(enc.decode(train_data[idx:idx+200].tolist()))
    print(f"\nNotice y is x shifted by 1 position!")

"""
One-time script: download TinyStories, tokenize, and save as .bin files.
Run this once, then use data.py to load the saved files.
"""
import os
import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

enc = tiktoken.get_encoding("gpt2")

# Step 1: Load dataset
print("Loading TinyStories dataset...")
ds = load_dataset("roneneldan/TinyStories")

# Step 2: Tokenize
def tokenize(example):
    ids = enc.encode_ordinary(example["text"])
    ids.append(enc.eot_token)
    return {"ids": ids, "len": len(ids)}

print("Tokenizing...")
tokens = ds.map(tokenize, num_proc=4, remove_columns=["text"], desc="Tokenizing")

# Step 3: Save to .bin files (memory-efficient, batch by batch)
data_dir = os.path.join(os.path.dirname(__file__), "data")
os.makedirs(data_dir, exist_ok=True)

for split_name in tokens.keys():
    print(f"Saving {split_name}.bin ...")
    total_len = np.sum(tokens[split_name]["len"], dtype=np.uint64)
    arr = np.memmap(os.path.join(data_dir, f"{split_name}.bin"),
                    dtype=np.uint16, mode="w+", shape=(total_len,))
    
    idx = 0
    num_shards = 64
    for shard_idx in tqdm(range(num_shards), desc=f"Writing {split_name}"):
        shard = tokens[split_name].shard(num_shards=num_shards, index=shard_idx, contiguous=True).with_format("numpy")
        batch = np.concatenate(shard["ids"])
        arr[idx : idx + len(batch)] = batch
        idx += len(batch)
    arr.flush()
    print(f"  {split_name}: {total_len:,} tokens saved")

print("Done!")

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
ds = load_dataset("roneneldan/TinyStoriesInstruct")


print(ds["train"][0])
import torch
import torch.nn as nn
import numpy as np

class GPTConfig:
    block_size = 256   # max sequence length
    vocab_size = 50257 # GPT-2 tokenizer vocab size
    n_layer    = 6     # number of transformer blocks
    n_head     = 4     # number of attention heads (256/4 = 64 per head)
    n_embd     = 256   # embedding dimension  → ~10M params
    dropout    = 0.1
    
class Embed(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        
    def forward(self, idx):
        B, T = idx.shape
        tok_emb = self.wte(idx)  
        pos = torch.arange(T, device=idx.device)  # (T,)
        pos_emb = self.wpe(pos)  # (T, n_embd)
        x = tok_emb + pos_emb  # (B, T, n_embd)
        
        return x





class Attention(nn.Module):
    def __init__(self, config):                          # fix 1: accept config
        super().__init__()
        self.dim = config.n_embd // config.n_head
        self.n_head = config.n_head
        self.q = nn.Linear(config.n_embd, self.dim)
        self.k = nn.Linear(config.n_embd, self.dim)
        self.v = nn.Linear(config.n_embd, self.dim)

    def forward(self, x):
        B, T, C = x.shape
        q = self.q(x)                                    # (B, T, dim)
        k = self.k(x)                                    # (B, T, dim)
        v = self.v(x)                                    # (B, T, dim)

        scores = q @ k.transpose(-2, -1)                 # fix 2: q @ k^T → (B, T, T)
        scores = scores / (self.dim ** 0.5)              # fix 3+4: scale by sqrt(head_size), before mask

        mask = torch.tril(torch.ones(T, T, device=x.device))   # lower triangle of 1s
        scores = scores.masked_fill(mask == 0, float('-inf'))   # fix 5+6: fill upper triangle

        weights = torch.softmax(scores, dim=-1)          # fix 7: softmax over last dim
        out = weights @ v                                # (B, T, dim)
        return out
    



class MultiHeadAttention(nn.Module):
   def __init__(self,config):
      super().__init__()
      self.config = config
      self.heads = nn.ModuleList([Attention(config) for _ in range(config.n_head)])
      self.c_proj = nn.Linear(config.n_embd, config.n_embd)  # project back to n_embd
   def forward(self,x):
      head_outputs = [head(x) for head in self.heads]
      x = torch.cat(head_outputs, dim=-1)  # (B, T, n_embd)
      x = self.c_proj(x)                   # (B, T, n_embd)
      return x





class Transformer_Block(nn.Module):
   def __init__(self,config):
      super().__init__()
      self.config = config
      self.ln1 = nn.LayerNorm(config.n_embd)
      self.attention_block = MultiHeadAttention(self.config)
      self.ln2 = nn.LayerNorm(config.n_embd)
      self.mlp = MLP(config)
   def forward(self, x):
      x = x + self.attention_block(self.ln1(x))  # residual around attention
      x = x + self.mlp(self.ln2(x))              # residual around MLP
      return x
   

class MLP(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.fc1    = nn.Linear(config.n_embd, 4 * config.n_embd)  # expand
        self.act    = nn.GELU()                                     # activation
        self.fc2    = nn.Linear(4 * config.n_embd, config.n_embd)  # contract
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, x):
        x = self.fc1(x)      # (B, T, 4*n_embd)
        x = self.act(x)
        x = self.fc2(x)      # (B, T, n_embd)
        x = self.dropout(x)
        return x

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config

        # 1. Embeddings
        self.embed = Embed(config)

        # 2. Dropout after embedding
        self.drop = nn.Dropout(config.dropout)

        # 3. Stack of N transformer blocks
        self.blocks = nn.Sequential(*[Transformer_Block(config) for _ in range(config.n_layer)])

        # 4. Final LayerNorm
        self.ln_f = nn.LayerNorm(config.n_embd)

        # 5. Output head: project n_embd → vocab_size (logits)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def forward(self, idx, targets=None):
        # idx: (B, T) token ids
        x = self.embed(idx)          # (B, T, n_embd)
        x = self.drop(x)
        x = self.blocks(x)           # (B, T, n_embd) — through all transformer blocks
        x = self.ln_f(x)             # (B, T, n_embd)
        logits = self.lm_head(x)     # (B, T, vocab_size)

        # Compute loss if targets are provided (training)
        loss = None
        if targets is not None:
            # logits: (B, T, vocab_size) → flatten to (B*T, vocab_size)
            # targets: (B, T)            → flatten to (B*T,)
            loss = nn.functional.cross_entropy(
                logits.view(-1, logits.size(-1)),
                targets.view(-1)
            )

        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0):
        """
        Autoregressively generate max_new_tokens tokens.
        idx: (B, T) starting token ids
        temperature: >1 = more random, <1 = more focused
        """
        for _ in range(max_new_tokens):
            # crop sequence to block_size if it gets too long
            idx_cond = idx[:, -self.config.block_size:]

            # forward pass — get logits only (no targets, no loss)
            logits, _ = self(idx_cond)          # (B, T, vocab_size)

            # take only the last position's logits
            logits = logits[:, -1, :] / temperature  # (B, vocab_size)

            # convert to probabilities
            probs = torch.softmax(logits, dim=-1)    # (B, vocab_size)

            # sample next token from the distribution
            next_token = torch.multinomial(probs, num_samples=1)  # (B, 1)

            # append to sequence and loop
            idx = torch.cat([idx, next_token], dim=1)  # (B, T+1)

        return idx


# ── End-to-end test ───────────────────────────────────────────────────────────
if __name__ == "__main__":
    import tiktoken
    config = GPTConfig()
    model  = GPT(config)
    model.eval()

    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params/1e6:.1f}M\n")

    enc = tiktoken.get_encoding("gpt2")

    # Start with a prompt
    prompt = "Once upon a time"
    prompt_ids = enc.encode(prompt)
    idx = torch.tensor(prompt_ids).unsqueeze(0)  # (1, T)

    print(f"Prompt: {prompt!r}")
    print(f"Generating 50 tokens from untrained model...\n")

    output_ids = model.generate(idx, max_new_tokens=50, temperature=1.0)
    output_text = enc.decode(output_ids[0].tolist())

    print(f"Output:\n{output_text}")
    print("\n(Gibberish is expected — the model hasn't been trained yet!")
    
#     x = model(idx)
#     print(f"Input shape:  {idx.shape}")
#     print(f"Output shape: {x.shape}")
#     print(f"Expected:     (32, 256, 384)")
#     print(f"\n✓ Embeddings working!" if x.shape == (32, 256, 384) else "✗ Shape mismatch!")

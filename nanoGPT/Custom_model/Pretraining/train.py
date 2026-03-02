import torch
import math
import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from model import GPT, GPTConfig
from data import Dataset_model

# ── configs ───────────────────────────────────────────────────────────────────
num_epochs       = 3
lr               = 3e-4
batch_size       = 8     # small to fit MPS VRAM
grad_accum_steps = 4     # effective batch = 8×4 = 32
data_pct         = 0.05  # 5% of data → ~1hr per epoch on MPS
device      = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

# ── model ─────────────────────────────────────────────────────────────────────
config = GPTConfig()
model  = GPT(config).to(device)
print(f"Training on {device} | {sum(p.numel() for p in model.parameters())/1e6:.1f}M params")

optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)

# ── data ──────────────────────────────────────────────────────────────────────
BASE_DIR  = os.path.dirname(os.path.abspath(__file__))
full_train = Dataset_model(os.path.join(BASE_DIR, 'data', 'train.bin'), config.block_size)
full_val   = Dataset_model(os.path.join(BASE_DIR, 'data', 'validation.bin'), config.block_size)

n_train = int(len(full_train) * data_pct)
n_val   = int(len(full_val)   * data_pct)
train_loader = DataLoader(Subset(full_train, range(n_train)), batch_size=batch_size, shuffle=True)
val_loader   = DataLoader(Subset(full_val,   range(n_val)),   batch_size=batch_size)
print(f"Train batches: {len(train_loader)} | Val batches: {len(val_loader)}\n")

# ── training ──────────────────────────────────────────────────────────────────
train_losses, val_losses = [], []

for epoch in range(1, num_epochs + 1):

    # --- train ---
    model.train()
    epoch_loss = 0
    pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{num_epochs} [train]")
    optimizer.zero_grad()
    for step, (x, y) in enumerate(pbar):
        x, y = x.to(device), y.to(device)
        _, loss = model(x, y)
        (loss / grad_accum_steps).backward()   # scale loss before accumulating
        epoch_loss += loss.item()
        pbar.set_postfix(loss=f"{loss.item():.3f}")

        if (step + 1) % grad_accum_steps == 0 or (step + 1) == len(train_loader):
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer.zero_grad()

    avg_train = epoch_loss / len(train_loader)
    train_losses.append(avg_train)

    # --- val ---
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for x, y in tqdm(val_loader, desc=f"Epoch {epoch}/{num_epochs} [val]  "):
            x, y = x.to(device), y.to(device)
            _, loss = model(x, y)
            val_loss += loss.item()

    avg_val = val_loss / len(val_loader)
    val_losses.append(avg_val)

    print(f"\nepoch {epoch} | train loss {avg_train:.3f} (ppl {math.exp(avg_train):.1f}) "
          f"| val loss {avg_val:.3f} (ppl {math.exp(avg_val):.1f})\n")

    # --- checkpoint ---
    ckpt_dir = os.path.join(BASE_DIR, 'models')
    os.makedirs(ckpt_dir, exist_ok=True)
    ckpt = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'train_loss': avg_train,
        'val_loss': avg_val,
        'config': config,
    }
    torch.save(ckpt, os.path.join(ckpt_dir, f'ckpt_epoch{epoch}.pt'))
    print(f"Checkpoint saved → models/ckpt_epoch{epoch}.pt")

# ── plot ──────────────────────────────────────────────────────────────────────
plt.figure(figsize=(8, 4))
plt.plot(range(1, num_epochs+1), train_losses, 'o-', label='train loss')
plt.plot(range(1, num_epochs+1), val_losses,   'o-', label='val loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training Loss Evolution')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('loss_curve.png', dpi=150)
print("Loss curve saved → loss_curve.png")


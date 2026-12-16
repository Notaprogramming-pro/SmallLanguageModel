import os, re, torch
import torch.nn as nn
from torch.nn import functional as F

TXT_FILE = "dataset.txt"
CHECKPOINT_FILE = "offline_slm_v2.pt"
BATCH_SIZE = 16
BLOCK_SIZE = 128
MAX_ITERS = 1500000
LEARNING_RATE = 5e-4
EVAL_INTERVAL = 250
SAVE_INTERVAL = 50000
N_EMBD = 128
N_HEAD = 4
N_LAYER = 4
DROPOUT = 0.1

torch.set_num_threads(6)
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"--- Running 100% Offline on: {device.upper()} ---")

def tokenize_text(text):
    return re.findall(r"\w+|[^\w\s]|\n", text)

class Head(nn.Module):
    def __init__(self, head_size):
        super().__init__()
        self.key = nn.Linear(N_EMBD, head_size, bias=False)
        self.query = nn.Linear(N_EMBD, head_size, bias=False)
        self.value = nn.Linear(N_EMBD, head_size, bias=False)
        self.register_buffer('tril', torch.tril(torch.ones(BLOCK_SIZE, BLOCK_SIZE)))
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        B, T, C = x.shape
        wei = self.query(x) @ self.key(x).transpose(-2, -1) * (C ** -0.5)
        wei = wei.masked_fill(self.tril[:T, :T] == 0, float('-inf'))
        wei = self.dropout(F.softmax(wei, dim=-1))
        return wei @ self.value(x)

class MultiHeadAttention(nn.Module):
    def __init__(self, num_heads, head_size):
        super().__init__()
        self.heads = nn.ModuleList([Head(head_size) for _ in range(num_heads)])
        self.proj = nn.Linear(N_EMBD, N_EMBD)
        self.dropout = nn.Dropout(DROPOUT)

    def forward(self, x):
        out = torch.cat([h(x) for h in self.heads], dim=-1)
        return self.dropout(self.proj(out))

class FeedForward(nn.Module):
    def __init__(self, n_embd):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd), nn.GELU(),
            nn.Linear(4 * n_embd, n_embd), nn.Dropout(DROPOUT),
        )

    def forward(self, x):
        return self.net(x)

class Block(nn.Module):
    def __init__(self, n_embd, n_head):
        super().__init__()
        self.sa = MultiHeadAttention(n_head, n_embd // n_head)
        self.ffwd = FeedForward(n_embd)
        self.ln1, self.ln2 = nn.LayerNorm(n_embd), nn.LayerNorm(n_embd)

    def forward(self, x):
        x = x + self.sa(self.ln1(x))
        return x + self.ffwd(self.ln2(x))

class ScratchSLM(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.token_embedding_table = nn.Embedding(vocab_size, N_EMBD)
        self.position_embedding_table = nn.Embedding(BLOCK_SIZE, N_EMBD)
        self.blocks = nn.Sequential(*[Block(N_EMBD, N_HEAD) for _ in range(N_LAYER)])
        self.ln_f = nn.LayerNorm(N_EMBD)
        self.lm_head = nn.Linear(N_EMBD, vocab_size)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        x = self.token_embedding_table(idx) + self.position_embedding_table(torch.arange(T, device=device))
        logits = self.lm_head(self.ln_f(self.blocks(x)))
        if targets is None:
            return logits, None
        return logits, F.cross_entropy(logits.view(B * T, -1), targets.view(B * T))

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.5):
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -BLOCK_SIZE:])
            probs = F.softmax(logits[:, -1, :] / temperature, dim=-1)
            idx = torch.cat((idx, torch.multinomial(probs, num_samples=1)), dim=1)
        return idx

if os.path.exists(CHECKPOINT_FILE):
    ckpt = torch.load(CHECKPOINT_FILE, map_location=device)
    stoi, itos = ckpt['stoi'], ckpt['itos']
    model = ScratchSLM(len(stoi)).to(device)
    model.load_state_dict(ckpt['model_state'])
    print(f"--- Loaded Clanker v2 ({len(stoi)} vocab tokens) ---")
else:
    with open(TXT_FILE, 'r', encoding='utf-8') as f:
        raw_text = f.read()
    clean_text = re.sub(r'https?://\S+|www\.\S+', '', raw_text)
    tokens = tokenize_text(clean_text)
    vocab = sorted(list(set(tokens)))
    stoi = {w: i for i, w in enumerate(vocab)}
    itos = {i: w for i, w in enumerate(vocab)}
    data = torch.tensor([stoi[w] for w in tokens], dtype=torch.long)

    model = ScratchSLM(len(vocab)).to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"--- Forging Clanker v2 | Params: {total_params:,} | Vocab: {len(vocab):,} ---")

    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_ITERS, eta_min=1e-5)

    for step in range(MAX_ITERS + 1):
        ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
        xb = torch.stack([data[i:i+BLOCK_SIZE] for i in ix]).to(device)
        yb = torch.stack([data[i+1:i+BLOCK_SIZE+1] for i in ix]).to(device)
        _, loss = model(xb, yb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        scheduler.step()

        if step % EVAL_INTERVAL == 0:
            print(f"Step {step:7d} / {MAX_ITERS} | Loss: {loss.item():.4f}")

        if step > 0 and step % SAVE_INTERVAL == 0:
            torch.save({'model_state': model.state_dict(), 'stoi': stoi, 'itos': itos}, CHECKPOINT_FILE)
            print(f"--- Auto-saved checkpoint at step {step:,} ---")

    torch.save({'model_state': model.state_dict(), 'stoi': stoi, 'itos': itos}, CHECKPOINT_FILE)
    print("--- Training Complete! Clanker v2 is awake. ---")

def detokenize(ids):
    out = ""
    for w in [itos[i] for i in ids]:
        out += w if (w in ".,!?:;)]\n" or out.endswith(("\n", "(", "[")) or not out) else " " + w
    return out

lower_stoi = {k.lower(): v for k, v in stoi.items()}
model.eval()

while True:
    prompt = input("\nYou: ").strip()
    if not prompt:
        continue
    if prompt.lower() == 'quit':
        break
    if prompt.lower() == 'retrain':
        os.remove(CHECKPOINT_FILE)
        print("Deleted brain. Re-run script!")
        break
    ids = [stoi.get(w, lower_stoi.get(w.lower())) for w in tokenize_text(f"User: {prompt}\nAssistant:")]
    ids = [i for i in ids if i is not None]
    if not ids:
        print("SLM: Speak known words, biological unit.")
        continue
    out = model.generate(torch.tensor([ids], dtype=torch.long, device=device), 200, 0.7)[0][len(ids):].tolist()
    reply = detokenize(out).split("User:")[0].split("Assistant:")[0].strip()
    print("SLM:", reply)

"""a small character level gpt for chess moves"""
import torch
import torch.nn as nn
import torch.nn.functional as F

CHARS = "\n ;abcdefgh12345678NBRQKOx+#=-"
stoi = {c: i for i, c in enumerate(CHARS)}
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def encode(s):
    return [stoi[c] for c in s]

class Block(nn.Module):
    def __init__(self, d, heads):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x):
        B, T, D = x.shape  # batch, characters, embedding size

        # q, k, v each have shape (B, heads, T, D / heads)
        q, k, v = (t.view(B, T, self.heads, -1).transpose(1, 2)
                   for t in self.qkv(self.ln1(x)).chunk(3, -1))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        y = y.transpose(1, 2).reshape(B, T, D)  # join the heads back together
        x = x + self.proj(y)
        return x + self.mlp(self.ln2(x))


class GPT(nn.Module):
    def __init__(self, d=256, heads=8, layers=6, block=384):
        super().__init__()
        self.cfg = dict(d=d, heads=heads, layers=layers, block=block)
        self.tok = nn.Embedding(len(CHARS), d)
        self.pos = nn.Embedding(block, d)
        self.blocks = nn.ModuleList(Block(d, heads) for _ in range(layers))
        self.ln = nn.LayerNorm(d)
        self.head = nn.Linear(d, len(CHARS))

        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, layer=None):
        # idx has shape (B, T)
        positions = torch.arange(idx.shape[1], device=idx.device)
        x = self.tok(idx) + self.pos(positions)  # (B, T, d)

        for i, block in enumerate(self.blocks):
            x = block(x)
            if i == layer:
                return x

        return self.head(self.ln(x))  # (B, T, number of characters)

    @torch.no_grad()
    def move(self, prompt):
        """writes the next move for text like ';e4 e5 '"""
        out = ""
        while len(out) < 8 and len(prompt + out) <= self.cfg["block"]:
            x = torch.tensor([encode(prompt + out)], device=DEVICE)  # (1, T)
            next_id = self(x)[0, -1].argmax().item()  # pick the top scoring character
            c = CHARS[next_id]
            if c in " \n;":
                break
            out += c
        return out


def load(path="ckpt.pt"):
    checkpoint = torch.load(path, map_location=DEVICE)
    model = GPT(**checkpoint["cfg"]).to(DEVICE)
    model.load_state_dict(checkpoint["model"])
    return model.eval()
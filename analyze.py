"""legal moves, board probe and failure analysis"""
import argparse, chess, torch, torch.nn.functional as F
from model import GPT, load, encode, DEVICE

def positions(path, games, block):
    """yields (prompt, board) before every move"""
    for i, line in enumerate(open(path)):
        if i == games:
            break
        board, prompt = chess.Board(), ";" #; new game
        for san in line.split():
            if len(prompt) + 8 > block:
                break
            yield prompt, board.copy(stack=False)
            board.push_san(san)
            prompt += san + " "

def labels(board):
    """64 squares: 0= empty, 1-6= my pieces, 7-12= opps pieces"""
    y = [0] * 64
    for sq, pc in board.piece_map().items():
        y[sq] = pc.piece_type + (0 if pc.color == board.turn else 6)
    return y

@torch.no_grad()
def activations(model, data, layer):
    # (1, t, d) -> last char only -> (d,)
    X = [model(torch.tensor([encode(p)], device=DEVICE), layer=layer)[0, -1].cpu() for p, _ in data]
    return torch.stack(X), torch.tensor([labels(b) for _, b in data]) #(n,d), (n,64)

def fit_probe(X, Y, epochs=30):
    probe = torch.nn.Linear(X.shape[1], 64 * 13).to(DEVICE) #64 sqs, 13 classes
    opt = torch.optim.AdamW(probe.parameters(), lr=1e-3, weight_decay=0.01)
    for _ in range(epochs):
        for i in torch.randperm(len(X)).split(256):
            out = probe(X[i].to(DEVICE)).view(-1, 13) # (b*64, 13)
            loss = F.cross_entropy(out, Y[i].to(DEVICE).flatten()) #(b*64,)
            opt.zero_grad(); loss.backward(); opt.step()
    return probe

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", default="ckpt.pt")
    p.add_argument("--probe-games", type=int, default=1000)
    p.add_argument("--test-games", type=int, default=200)
    p.add_argument("--layer", type=int, default=None)
    a = p.parse_args()
    torch.manual_seed(0)
    model = load(a.ckpt)
    layer = a.layer if a.layer is not None else model.cfg["layers"] * 2 // 3
    block = model.cfg["block"]
    # probe learns from val games
    # measured on test games
    tr = list(positions("data/val.txt", a.probe_games, block))
    te = list(positions("data/test.txt", a.test_games, block))
    for name, m in [("untrained", GPT(**model.cfg).to(DEVICE).eval()), ("trained", model)]:
        probe = fit_probe(*activations(m, tr, layer))
        X, Y = activations(m, te, layer)
        with torch.no_grad():
            pred = probe(X.to(DEVICE)).view(-1, 64, 13).argmax(-1).cpu() # (n,64)
        acc = (pred == Y).float().mean(1)
        print(f"{name}: probe square accuracy {acc.mean():.4f}")

    legal = []
    for prompt, board in te:
        try:
            board.parse_san(model.move(prompt)); legal.append(True)
        except ValueError:  # illegal  move
            legal.append(False)
    legal = torch.tensor(legal) # (n,)
    print(f"legal-move rate {legal.float().mean():.4f} on {len(te)} positions")

    ply = torch.tensor([b.ply() for _, b in te])
    print("\nphase       moves  n      probe_acc")
    for phase, lo, hi in [("opening", 0, 20), ("middle", 20, 60), ("late", 60, 10_000)]:
        for name, ok in [("legal", legal), ("illegal", ~legal)]:
            s = (ply >= lo) & (ply < hi) & ok
            if s.any():
                print(f"{phase:11} {name:7} {int(s.sum()):5}  {acc[s].mean():.4f}")
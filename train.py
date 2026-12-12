"""trains the chess gpt and saves checkpoints, run again to resume"""
import argparse
import math
import os
import random
import torch
import torch.nn.functional as F

from model import DEVICE, GPT, encode


def read_games(split):
    with open(f"data/{split}.txt") as file:
        return [";" + line.strip() for line in file]


def get_batch(games, batch_size, block):
    picked = random.choices(games, k=batch_size)
    rows = [encode(game[:block + 1]) for game in picked]

    #pad short games with 0
    longest = max(map(len, rows))
    padded = [row + [0] * (longest - len(row)) for row in rows]
    data = torch.tensor(padded, device=DEVICE)  # (B, T + 1)

    return data[:, :-1], data[:, 1:]  # both (B, T)


def get_loss(model, games, batch_size, block):
    x, y = get_batch(games, batch_size, block)
    with torch.autocast(DEVICE, dtype=torch.bfloat16, enabled=DEVICE == "cuda"):
        logits = model(x)  # (B, T, number of characters)
        return F.cross_entropy(
            logits.flatten(0, 1),  # (B * T, number of characters)
            y.flatten(),  # (B * T,)
            ignore_index=0,
        )


def get_lr(step, steps, warmup, max_lr):
    if step < warmup:
        return max_lr * (step + 1) / warmup
    progress = (step - warmup) / (steps - warmup)
    return max_lr * 0.5 * (1 + math.cos(math.pi * progress))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--d", type=int, default=256)
    parser.add_argument("--heads", type=int, default=8)
    parser.add_argument("--layers", type=int, default=6)
    parser.add_argument("--block", type=int, default=384)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--out", default="ckpt.pt")
    args = parser.parse_args()

    torch.manual_seed(0)
    train_games = read_games("train")
    val_games = read_games("val")

    model = GPT(args.d, args.heads, args.layers, args.block).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    start = 0
    warmup = max(1, args.steps // 20)

    if os.path.exists(args.out):
        checkpoint = torch.load(args.out, map_location=DEVICE)
        model.load_state_dict(checkpoint["model"])
        optimizer.load_state_dict(checkpoint["opt"])
        start = checkpoint["step"]

    for step in range(start, args.steps):
        for group in optimizer.param_groups:
            group["lr"] = get_lr(step, args.steps, warmup, args.lr)

        loss = get_loss(model, train_games, args.batch, args.block)
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()

        if (step + 1) % 500 == 0 or step + 1 == args.steps:
            with torch.no_grad():
                losses = [
                    get_loss(model, val_games, args.batch, args.block).item()
                    for _ in range(20)
                ]
            val_loss = sum(losses) / len(losses)
            print(f"step {step + 1} train {loss.item():.3f} val {val_loss:.3f}", flush=True)
            torch.save(
                {
                    "model": model.state_dict(),
                    "opt": optimizer.state_dict(),
                    "step": step + 1,
                    "cfg": model.cfg,
                },
                args.out,
            )


if __name__ == "__main__":
    main()
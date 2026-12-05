"""turns a lichess .pgn or .pgn.zst file into train, val and test text files"""
import argparse, io, os, random
import chess.pgn

def open_pgn(path):
    if path.endswith(".zst"):
        import zstandard
        raw = zstandard.ZstdDecompressor().stream_reader(open(path, "rb"))
        return io.TextIOWrapper(raw, encoding="utf-8")
    return open(path, encoding="utf-8")

def rating(headers, key):
    v = headers.get(key, "")
    return int(v) if v.isdigit() else 0

def is_wanted(game, min_elo):
    headers = game.headers
    weakest = min(rating(headers, "WhiteElo"), rating(headers, "BlackElo"))
    return (
        weakest >= min_elo
        and "Bullet" not in headers.get("Event", "")
        and headers.get("Variant", "Standard") == "Standard"
        and not game.errors
    )

def to_line(game):
    board = game.board()
    moves = []
    for move in game.mainline_moves():
        moves.append(board.san(move))
        board.push(move)
    return " ".join(moves)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("pgn")
    parser.add_argument("--games", type=int, default=300_000)
    parser.add_argument("--min-elo", type=int, default=1500)
    args = parser.parse_args()

    os.makedirs("data", exist_ok=True)
    files = {name: open(f"data/{name}.txt", "w") for name in ("train", "val", "test")}
    random.seed(0)
    seen = set()  #skip repeated games
    kept = 0
    source = open_pgn(args.pgn)

    while kept < args.games:
        game = chess.pgn.read_game(source)
        if game is None:
            break
        if not is_wanted(game, args.min_elo):
            continue

        line = to_line(game)
        if len(line.split()) < 10 or line in seen:
            continue
        seen.add(line)

        # about 96% train, 2% val and 2% test
        split = random.choices(["train", "val", "test"], [0.96, 0.02, 0.02])[0]
        files[split].write(line + "\n")
        kept += 1

    source.close()
    for file in files.values():
        file.close()
    print("kept", kept, "games")


if __name__ == "__main__":
    main()
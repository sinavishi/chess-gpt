# Chess-GPT

**Does a character-level Transformer trained only on chess moves learn where the pieces are?**

A 4.85M-parameter decoder-only Transformer, written in PyTorch and trained from scratch on move text in standard algebraic notation (SAN).
It is given no board and no rules, yet **89.42% of its greedily decoded moves are legal** and a linear probe reads the board from its activations with **81.60% per-square accuracy**, against 70.56% for a randomly initialised model.

![Gradio demo](assets/demo.png)

## Results

20,000-step model:

| Metric | Result |
|---|---|
| Legal-move rate (greedy, 13,630 test positions) | **89.42%** |
| Linear probe per-square accuracy, trained model | **81.60%** |
| Linear probe per-square accuracy, random initialisation | 70.56% |
| Reduction in probe error over random initialisation | **37.5%** |

A longer 60,000-step run reached about **94.5%** legal moves. Its checkpoint and full evaluation log were not retained. All other results refer to the 20,000-step model.

## Method

```mermaid
flowchart LR
    A[Lichess PGN] --> B[Filter and dedup] --> C[SAN text] --> D[Character-level GPT]
    D --> E[Greedy move generation]
    D --> F[Block 5 activations] --> G[Linear probe] --> H[64 x 13 board]
```

### Data

233,080 games from the January 2024 [Lichess open database](https://database.lichess.org/): standard chess, both players rated 1500+, no bullet, at least 10 half-moves, deduplicated.
Games are split 96% / 2% / 2% into train, validation and test.

### Model

6 pre-LayerNorm blocks, 8 causal attention heads, width 256 and 4x GELU MLPs. The vocabulary has 30 symbols. The context is 384 characters.

| Component | Parameters |
|---|---|
| Token + position embeddings | 105,984 |
| 6 Transformer blocks | 4,738,560 |
| Final LayerNorm + output head | 8,222 |
| **Total** | **4,852,766** |

### Training

| Setting | Value |
|---|---|
| Steps / batch size | 20,000 / 64 games |
| Optimizer | AdamW, weight decay 0.1 |
| Peak learning rate | 3e-4 |
| Schedule | 1,000-step linear warmup, then cosine decay |
| Gradient clipping | Global norm 1.0 |
| Precision | bfloat16 autocast (T4 GPU) |


### Probing

A single linear layer (256 → 832) reads the output of block 5 of 6 just before a move and predicts all 64 squares over 13 classes (empty, 6 own pieces, 6 opponent pieces). The GPT stays frozen. The probe is trained on positions from up to 1,000 validation games (AdamW, 30 epochs) and tested on 200 test games. The baseline is the same probe on a randomly initialised GPT.

## Failure analysis

Do illegal moves coincide with a worse internal picture of the board? The table shows the probe's per-square accuracy, split by whether the model's move was legal (opening: first 20 half-moves; middle: next 40; late: the rest).

| Phase | Accuracy, legal (positions) | Accuracy, illegal (positions) | Gap (points) |
|---|---|---|---|
| Opening | 93.28% (3,949) | 87.20% (36) | 6.08 |
| Middle | 76.61% (5,903) | 74.87% (909) | 1.74 |
| Late | 77.92% (2,336) | 77.32% (497) | 0.60 |

Probe accuracy is lower for illegal moves in every phase, but only slightly after the opening. The larger opening gap rests on just 36 positions. Overall, this is weak evidence of a link between linearly decodable board errors and illegal moves.

## Quickstart

```bash
pip install -r requirements.txt
python prepare.py games.pgn.zst   # a dump from database.lichess.org
python train.py
python analyze.py
python app.py
```

## Limitations

- One model size, one seed and one probed layer.
- A linear probe shows what can be decoded, not what the model uses. No causal interventions were run.
- The legal/illegal comparison is correlational and has no confidence intervals.
- Only the first 384 characters of each game are used, so long endgames are not covered.

## Next steps

- Compare with a 4-layer, 128-wide model
- Probe every layer
- Rerun the 60,000-step model with the full probe and failure analysis
- Add activation interventions
"""A tiny character-level Transformer (GPT style) trained on CPU, as a baseline for the engine.

It uses exactly the same data as the C++ report:
  * the text is cut at 90%: first 90% = train, last 10% = test
  * the vocabulary is <unk> plus the characters of the training text
  * perplexity = exp(average negative log-likelihood per character) on the test text

Training runs for a fixed time budget (--minutes), not a fixed number of steps.
Prints one JSON line with the results.

    python benchmarks/transformer_baseline.py --data data/tinyshakespeare.txt --minutes 8
"""
import argparse
import json
import math
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F


class Block(nn.Module):
    """One Transformer block: causal self-attention, then a small MLP (both with residuals)."""

    def __init__(self, d_model, n_heads):
        super().__init__()
        self.n_heads = n_heads
        self.ln1 = nn.LayerNorm(d_model)
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = nn.Sequential(nn.Linear(d_model, 4 * d_model), nn.GELU(), nn.Linear(4 * d_model, d_model))

    def forward(self, x):
        batch, length, width = x.shape
        q, k, v = self.qkv(self.ln1(x)).split(width, dim=2)
        # (batch, length, width) -> (batch, heads, length, width / heads)
        q, k, v = (t.view(batch, length, self.n_heads, width // self.n_heads).transpose(1, 2) for t in (q, k, v))
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(y.transpose(1, 2).reshape(batch, length, width))
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    def __init__(self, vocab_size, block_size, d_model, n_layers, n_heads):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(block_size, d_model)
        self.blocks = nn.Sequential(*[Block(d_model, n_heads) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, idx):
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(idx.shape[1]))
        return self.head(self.ln_f(self.blocks(x)))


def load_data(path):
    text = open(path, encoding="utf-8", errors="replace").read()
    cut = int(len(text) * 0.9)
    train_text, test_text = text[:cut], text[cut:]
    vocab = ["<unk>"] + sorted(set(train_text))
    to_id = {c: i for i, c in enumerate(vocab)}
    encode = lambda s: torch.tensor([to_id.get(c, 0) for c in s], dtype=torch.long)
    return encode(train_text), encode(test_text), len(vocab)


def get_batch(data, batch_size, block_size):
    starts = torch.randint(len(data) - block_size - 1, (batch_size,))
    x = torch.stack([data[s : s + block_size] for s in starts])
    y = torch.stack([data[s + 1 : s + block_size + 1] for s in starts])
    return x, y


@torch.no_grad()
def test_perplexity(model, data, block_size, batch_size=64):
    """Scores every character of `data` (except the very first) exactly once.

    Windows overlap by half; in each window only the characters that were not scored yet
    are counted, so every scored character has at least block_size / 2 characters of context
    (except in the first window).
    """
    model.eval()
    stride = block_size // 2
    last_start = len(data) - 1 - block_size
    starts = list(range(0, last_start + 1, stride))
    if starts[-1] != last_start:
        starts.append(last_start)

    total_nll, count, covered = 0.0, 0, 0
    for i in range(0, len(starts), batch_size):
        chunk = starts[i : i + batch_size]
        x = torch.stack([data[s : s + block_size] for s in chunk])
        y = torch.stack([data[s + 1 : s + block_size + 1] for s in chunk])
        logits = model(x)
        nll = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
        nll = nll.view(len(chunk), block_size)
        for row, s in enumerate(chunk):
            first = max(0, covered - s)  # skip the targets that an earlier window already scored
            total_nll += nll[row, first:].sum().item()
            count += block_size - first
            covered = s + block_size
    assert count == len(data) - 1, (count, len(data))
    return math.exp(total_nll / count)


@torch.no_grad()
def query_latency(model, data, context_len, queries=300):
    """Time to get the top-5 next characters for one context (a full forward pass, no cache)."""
    model.eval()
    starts = torch.randint(len(data) - context_len - 1, (queries + 20,))
    times = []
    for n, s in enumerate(starts):
        x = data[s : s + context_len].unsqueeze(0)
        t0 = time.perf_counter()
        model(x)[0, -1].topk(5)
        if n >= 20:  # the first 20 are warm-up
            times.append((time.perf_counter() - t0) * 1e6)
    times.sort()
    return times[len(times) // 2], times[min(len(times) - 1, len(times) * 99 // 100)]


def peak_memory_mb():
    try:
        import psutil

        return psutil.Process().memory_info().rss / 2**20
    except ImportError:
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="data/tinyshakespeare.txt")
    parser.add_argument("--minutes", type=float, default=8.0, help="training time budget")
    parser.add_argument("--block", type=int, default=128)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--d-model", type=int, default=128)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-3)
    parser.add_argument("--seed", type=int, default=1)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    train, test, vocab_size = load_data(args.data)
    model = TinyGPT(vocab_size, args.block, args.d_model, args.layers, args.heads)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"vocab {vocab_size}, params {n_params:,}, threads {torch.get_num_threads()}", file=sys.stderr)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)

    def train_step(lr):
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, y = get_batch(train, args.batch, args.block)
        loss = F.cross_entropy(model(x).view(-1, vocab_size), y.view(-1))
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        return loss.item()

    # Train until the time budget is used up. The learning rate follows the elapsed fraction of
    # the budget: a short warm-up, then cosine decay down to 10%.
    budget = args.minutes * 60
    model.train()
    for _ in range(3):  # a few throw-away steps so that start-up costs are not counted
        train_step(args.lr * 0.1)
    start = time.perf_counter()
    total_steps = 0
    while True:
        progress = (time.perf_counter() - start) / budget
        if progress >= 1.0:
            break
        if progress < 0.03:
            lr = args.lr * max(progress / 0.03, 0.05)
        else:
            lr = args.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * (progress - 0.03) / 0.97)))
        loss = train_step(lr)
        total_steps += 1
        if total_steps % 200 == 0:
            print(f"step {total_steps} loss {loss:.3f} elapsed {time.perf_counter() - start:.0f}s", file=sys.stderr)
    train_seconds = time.perf_counter() - start
    tokens_seen = total_steps * args.batch * args.block

    ppl = test_perplexity(model, test, args.block)
    p50_full, p99_full = query_latency(model, test, args.block)
    p50_short, p99_short = query_latency(model, test, 5)

    print(json.dumps({
        "variant": "pytorch-transformer",
        "tokenizer": "char",
        "vocab": vocab_size,
        "params": n_params,
        "model_mb_fp32": round(n_params * 4 / 2**20, 2),
        "layers": args.layers, "d_model": args.d_model, "heads": args.heads,
        "block": args.block, "batch": args.batch,
        "steps": total_steps,
        "train_seconds": round(train_seconds, 1),
        "tokens_seen": tokens_seen,
        "epochs": round(tokens_seen / len(train), 2),
        "tokens_per_s": round(tokens_seen / train_seconds),
        "perplexity": round(ppl, 4),
        "p50_us_ctx_full": round(p50_full, 1), "p99_us_ctx_full": round(p99_full, 1),
        "p50_us_ctx5": round(p50_short, 1), "p99_us_ctx5": round(p99_short, 1),
        "torch_threads": torch.get_num_threads(),
        "torch_version": torch.__version__,
        "process_rss_mb": peak_memory_mb(),
    }))


if __name__ == "__main__":
    main()

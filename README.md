# Online Sparse State-Graph Engine

A CPU-only, C++17 engine that **learns online from a token stream** by growing a sparse, weighted graph
of states and transitions (a count-based, variable-order n-gram), and predicts the next token by walking
that graph with back-off to shorter contexts. No GPU, no gradient descent.

It is a learning/portfolio project. It is **not** a competitor to neural language models, and the
benchmarks below say so plainly: on TinyShakespeare a tiny Transformer reaches a clearly better
perplexity than this engine; the engine's strengths are speed, tiny memory, and updating in place.

## How it works

```
 text ──► Tokenizer ──► token ids ──► Model<G> ───────────────────────────┐
          (char | word)               │                                   │
                                      │ learn(token)  (online update)     │ top_k / sample / probability
                                      ▼                                   ▼
                    for every context length k = 0 .. max_order:    walk the contexts from longest to
                      key   = hash(last k tokens)                   shortest, back off when unseen,
                      graph.add(key, token)  → count + 1            smooth the counts into probabilities
                                      │                                   ▲
                                      ▼                                   │
        ┌────────────────────────────────────────────────────────────────┴─────────────┐
        │  Graph store G  (all offer: add, lookup, for_each_edge)                        │
        │                                                                                │
        │  Graph         hash map: state key ─► { total, sorted edges [(token,count)] }  │
        │  CompactGraph  CSR snapshot: keys[] offsets[] edges[]  (read-only, small)      │
        │  HybridGraph   CompactGraph (big, old data) + Graph (small, new data)          │
        │                folded together by compact() when the new part grows            │
        └───────────────────────────────┬─────────────────────────────────────────────┘
                                        │ save / load  (same layout as CompactGraph)
                                        ▼
                                  binary snapshot file
```

- **State** = a context of up to `max_order` tokens, identified by a 64-bit hash. **Edge** = (next token, count).
- **Online update**: one token adds 1 to `max_order + 1` edges. The cost does not depend on how much the model has already learned.
- **Prediction**: the default is *interpolated absolute discounting* (real probabilities that sum to 1, used for perplexity). *Stupid backoff* is also available (scores, not probabilities).
- **Merge**: `Graph::merge` adds the counts of two graphs. They must share one tokenizer vocabulary and `max_order`.

Code map: `include/ssg/` + `src/` (library), `tests/` (GoogleTest), `benchmarks/` (Google Benchmark, the report tool, baselines).
New to the C++ used here? See [docs/learning-notes.md](docs/learning-notes.md).

## Build, test, run

You need a C++17 compiler and CMake 3.16+. GoogleTest and Google Benchmark are downloaded automatically.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release     # always say Release when you benchmark!
cmake --build build --parallel
ctest --test-dir build --output-on-failure          # 71 unit tests
```

Options: `-DSSG_BUILD_TESTS=OFF`, `-DSSG_BUILD_BENCHMARKS=OFF`, and `-DSSG_SANITIZE=ON` (AddressSanitizer, plus UBSan on GCC/Clang).
With Visual Studio generators add `--config Release` to the build and ctest commands.

```bash
python benchmarks/get_data.py                                        # downloads TinyShakespeare
./build/ssg train data/tinyshakespeare.txt shakespeare --order 5 --holdout 0.1
./build/ssg generate shakespeare --prompt "ROMEO:" --length 300 --seed 7
./build/ssg eval shakespeare some_other_text.txt
./build/ssg train more.txt more --vocab shakespeare --order 5        # reuse the vocabulary...
./build/ssg merge shakespeare more combined                          # ...so the graphs can be merged
./build/ssg info combined
```

Example (char level, order 5, `--seed 7`; it is a statistical parrot, not a writer):

```
ROMEO:
My lords,
When when I have to have be so the Duke of carefull of the veins
Thanks, a bark night
That where is the thou, wife were be lazy from all;
```

## Benchmarks

**Setup.** TinyShakespeare (1,115,394 characters), the text cut at 90% / 10% into train / test. One machine:
Windows 11, 16 logical CPUs, MSVC 2019 `/O2`, single-threaded engine. The vocabulary comes from the training text only.
Perplexity is per token on the held-out last 10% (111,539 characters). Engine settings (order, discount) were chosen on a
validation slice carved out of the training text, **never on the test text** (`benchmarks/run_all.py`, "tune").
Train speed and memory are the median of 3 runs, each in a fresh process. Query latency is for "top-5 next tokens" with a
4-character context, timed one query at a time over 5,000 contexts from the test text.
Raw results: `benchmarks/results/`. Reproduce with `python benchmarks/run_all.py --build-dir build` and
`python benchmarks/transformer_baseline.py --minutes 8`.

### Character level (the main comparison)

| model | test perplexity | train speed | query p50 / p99 | memory |
|---|---|---|---|---|
| **Engine, hash-map graph** (order 4) | **5.43** | 4.3 M tokens/s | 3.2 µs / 9.8 µs | 6.3 MB (34 B/edge) |
| Engine, hybrid graph (order 4) | 5.43 | 3.1 M tokens/s | 5.1 µs / 15.4 µs | 4.0 MB (20 B/edge) |
| Engine, compact snapshot (loaded from disk) | 5.43 | loads in 3 ms | 3.4 µs / 9.4 µs | 2.0 MB (11 B/edge) |
| Plain n-gram, best order on validation (3) | 7.07 | 26 M tokens/s | 0.6 µs / 2.2 µs | 5.8 MB (125 B/edge) |
| Plain n-gram, same order as the engine (4) | 8.85 | 6.9 M tokens/s | 0.9 µs / 4.4 µs | 22.7 MB (179 B/edge) |
| **Tiny PyTorch Transformer** (4 layers, d=128, 0.83 M params, 8 min on 10 CPU threads) | **4.51** | 18.6 k tokens/s | 5.1 ms / 10 ms (128-char context), 2.2 ms / 3.0 ms (5-char) | 3.2 MB of weights, fixed size |

"Memory" is how much the process's working set grew while building the model (measured with the OS, so it includes allocator
overhead). A formula-based estimate of just the data structures is in the JSON (`formula_bytes_per_edge`: 26.6 / 18.6 / 13.7).
Edges differ between rows because each model stores a different amount: the engine keeps all orders 0..4 (194 k edges), the
order-3 plain n-gram keeps 49 k.

### Word level (engine only)

| model | test perplexity | train speed | query p50 / p99 | memory |
|---|---|---|---|---|
| Engine, hash-map graph (order 2) | 181.6 | 4.0 M tokens/s | 9.1 µs / 118 µs | 11.2 MB |
| Engine, compact snapshot | 181.6 | loads in 4 ms | 8.3 µs / 125 µs | 3.3 MB |
| Plain n-gram, best order (1) | 1174 | 14 M tokens/s | 24 µs / 286 µs | 9.5 MB |

Vocabulary 13,718 words, on only 1 M characters (about 200 k words) of training data. Word and character perplexity
are **not comparable** (different units), and I did not train a word-level Transformer.

### Where the engine loses (read this part)

- **Quality.** The Transformer wins: 4.51 vs 5.43. It is a single configuration and a single seed, not tuned, and it
  trained for only 8.9 epochs, so the gap could change either way with more care. But the engine cannot be expected to match
  a neural model on text this structured; it sees at most 4 characters of context.
- **It beats the plain n-gram on quality, but loses on raw speed.** The plain n-gram does one hash lookup per token; the engine does
  5 (one per context length). That makes the baseline about 6x faster to train and 3-5x faster to query here. What the extra work
  buys is perplexity (5.43 vs 7.07 at its best order) and robustness: the plain n-gram gets *worse* quickly as you raise the order
  (8.85 at order 4), while the engine stays usable.
- **Higher orders do not keep helping.** On validation the engine's perplexity is best at order 4 and rises after that (5.1 at order
  4, 6.0 at order 8 with the best discount). Plain absolute discounting gives too much weight to rare long contexts.
  Kneser-Ney smoothing is the standard fix; not done.
- **The hybrid graph costs more than it saves at this size.** It is slower than the hash map for learning (3.1 vs 4.3 M tokens/s)
  and queries (5.1 vs 3.2 µs); its memory advantage is real but modest (20 vs 34 B/edge). It is meant for models that are much
  bigger than this dataset, which I did not test.
- **Compaction pauses.** Folding the delta into the base is synchronous: about 27 ms for a 194 k-edge graph
  (`BM_BuildCompactSnapshot`), during which the `add` call that triggers it is blocked.
- **Test perplexity is higher than validation** (5.43 vs 5.13 for the same settings) because the last 10% of the file is a different
  part of the text. Numbers depend on where the cut falls.

### The profiled optimization (milestone 6)

`ssg_micro_bench` times the pieces of a query separately (Release build):

| piece | time |
|---|---|
| `make_key` (hash a 5-token context) | 4.6 ns |
| find a state in the compact graph, binary search over all keys (before) | 119 ns |
| find a state in the compact graph, with the bucket index (after) | **42 ns** (2.8x faster) |

A probability query looks up as many as 6 states (one per context length), so finding states is most of its time, and hashing is negligible. (These micro-benchmarks use 5-token contexts; the report above uses 4.)
Because the keys are hashes (uniformly spread), a small table indexed by the top bits of the key jumps straight to the right
neighbourhood, and the binary search only covers about 2 keys.

| operation (compact graph) | before | after |
|---|---|---|
| `probability` | 549 ns | 206 ns (2.7x) |
| `top_k(5)` | 6.4 µs | 4.0 µs (1.6x) |
| end-to-end top-5 p50, TinyShakespeare report | 4.7 µs | 3.4 µs |

This is micro-benchmark profiling (timing the parts), not a sampling profiler; I did not have one on this machine.

### Two bugs the benchmarks caught

1. My first benchmark run was accidentally a **Debug build** (the CMake bundled with Visual Studio defaulted to Debug), which made
   everything 5-10x slower. All numbers above are from a Release build. CMake now warns if you benchmark a Debug build.
2. The hybrid graph recomputed "how many distinct next tokens" by walking both edge lists on every lookup. On the word-level
   vocabulary, a query that fell back to the empty context (13,718 edges) took seconds. Fixed by counting new edges when they are
   inserted; separately, each context now offers only its most frequent edges as top-k candidates (see Limitations).

## Limitations

- **Hash keys can collide.** States are identified by a 64-bit hash, not by the tokens themselves. For 2 million states the chance of
  any collision is about 1 in 10 million; a collision silently mixes two contexts.
- **`top_k` and `sample` are approximate.** Each context offers its 32 (or 4k) most frequent edges as candidates, so a rare token
  that would barely have made the top k can be missed. `probability` and `perplexity` are exact.
- **Counts are 32-bit** and saturate at 4.29 billion. A snapshot holds at most 2^32 edges.
- **Snapshots use the machine's byte order** (fine on x86/ARM, not portable to big-endian). The loader validates the file, and
  there are tests that corrupt files, but the format has no checksum.
- **Memory-mapped loading is not implemented.** `load` reads the file into memory (3-4 ms for these models). The snapshot layout was
  designed so mmap is possible later, but it has not been done or tested.
- **Character level is byte level**: a non-ASCII UTF-8 character becomes several tokens.
- **Not thread-safe**, and compaction is not done in the background.
- **Merging needs identical vocabularies** (the CLI checks this) and the same `max_order`.
- **Vocabulary growth is only partly "online"**: `Tokenizer::fit` and `Model::set_vocab_size` support new tokens at any time, but the
  CLI and benchmarks fit the vocabulary once up front. I did not benchmark test-then-train (`online_perplexity` exists and is tested).
- **Sanitizers and CI are not verified locally.** The CI file (Linux GCC with ASan+UBSan, macOS, Windows) has not run yet, since there is
  no GitHub remote yet. On this Windows machine, the AddressSanitizer runtime of the installed MSVC 2019 fails to start (even for a trivial
  program), so I could not run ASan here. The code was built and its 71 tests pass with MSVC (Debug and Release).
  Not compiled with GCC or Clang yet, so expect to fix a warning or two on the first CI run.
- **The Transformer baseline is a small, quick one** (one seed, 8 minutes, untuned), and its throughput varied between my two runs
  (33 k and 18.6 k tokens/s; the longer run is reported). Comparisons of speed between a 10-thread PyTorch run and a single-threaded
  engine are not like for like.

## What I would do next

1. Kneser-Ney (or per-order discounts) so higher orders help instead of hurt, then re-measure perplexity vs order.
2. Run the CI, fix whatever GCC/Clang/UBSan find, and add a sanitizer run for the benchmarks' data paths.
3. Memory-mapped snapshot loading and a checksum/endianness field in the file header.
4. Background compaction (build the new snapshot on another thread, swap atomically), plus a larger corpus to see if the hybrid layout pays off.
5. Pruning rare states and exact (not approximate) top-k with an upper-bound search.
6. A fairer neural baseline: tuned, equal-thread-count, several seeds, and the word-level comparison.

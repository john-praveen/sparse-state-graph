# Online Sparse State-Graph Engine

A CPU-only C++17 engine that learns online from a token stream. It grows a sparse, weighted graph of
states (contexts) and transitions (next token, count), and predicts the next token by looking up the
current context and backing off to shorter contexts when it was never seen. No GPU, no gradient descent.

## Architecture

```
 text ──► Tokenizer ──► token ids ──► Model<G>
          (char | word)               │
                                      │ learn(token)               top_k / sample / probability
                                      ▼                                      ▲
                 for each context length k = 0 .. max_order:        look up the contexts from longest
                   key = hash(last k tokens)                        to shortest, back off when unseen,
                   graph.add(key, token)   (count + 1)              smooth counts into probabilities
                                      │                                      │
                                      ▼                                      │
        ┌─────────────────────────────────────────────────────────────────────┴──┐
        │ Graph store G  (add, lookup, for_each_edge)                              │
        │                                                                          │
        │ Graph         hash map: state key -> { total, sorted edges (token,count) }│
        │ CompactGraph  CSR snapshot: keys[] offsets[] edges[]  (read-only, small)  │
        │ HybridGraph   CompactGraph (old data) + Graph (new data), merged by       │
        │               compact() when the new part grows                           │
        └─────────────────────────────────┬────────────────────────────────────────┘
                                          │ save / load (same layout as CompactGraph)
                                          ▼
                                   binary snapshot file
```

- **State**: a context of up to `max_order` tokens, identified by a 64-bit hash. **Edge**: (next token, count).
- **Online update**: each token adds 1 to `max_order + 1` edges.
- **Prediction**: interpolated absolute discounting (real probabilities, used for perplexity), or stupid backoff (scores that do not sum to 1).
- **Merge**: `Graph::merge` adds the counts of two graphs. They need the same tokenizer vocabulary and `max_order`.

Layout: `include/ssg/` and `src/` (library), `tests/` (GoogleTest, 71 tests), `benchmarks/` (Google Benchmark, report tool, baselines).

## Build, test, run

Needs a C++17 compiler and CMake 3.16+. GoogleTest and Google Benchmark are downloaded by CMake.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
```

Options: `-DSSG_BUILD_TESTS=OFF`, `-DSSG_BUILD_BENCHMARKS=OFF`, `-DSSG_SANITIZE=ON` (AddressSanitizer, plus UBSan on GCC/Clang).
With Visual Studio generators add `--config Release`. Benchmark only in a Release build.

```bash
python benchmarks/get_data.py                                         # downloads TinyShakespeare
./build/ssg train data/tinyshakespeare.txt model --order 5 --holdout 0.1
./build/ssg generate model --prompt "ROMEO:" --length 300 --seed 7
./build/ssg eval model other.txt
./build/ssg train more.txt more --vocab model --order 5               # reuse the vocabulary...
./build/ssg merge model more combined                                 # ...so the graphs can be merged
./build/ssg info combined
```

## Benchmarks

TinyShakespeare, 1,115,394 characters, split 90% train / 10% test. Windows 11, 16 logical CPUs, MSVC 2019 `/O2`,
single-threaded engine. Order and discount were chosen on a validation slice of the training part, not on the test text.
Each variant ran 3 times in a fresh process; the median-speed run is shown. Latency is "top-5 next tokens" for one context
at a time (5,000 test contexts). Memory is the growth of the process working set. Results are in `benchmarks/results/`.

```bash
python benchmarks/run_all.py --build-dir build             # engine and n-gram baseline
python benchmarks/transformer_baseline.py --minutes 8      # PyTorch baseline (pip install -r benchmarks/requirements.txt)
```

### Character level

| model | test perplexity | train speed | query p50 / p99 | memory |
|---|---|---|---|---|
| Engine, hash-map graph (order 4) | 5.43 | 4.3 M tokens/s | 3.2 µs / 9.8 µs | 6.3 MB (34 B/edge) |
| Engine, hybrid graph (order 4) | 5.43 | 3.1 M tokens/s | 5.1 µs / 15.4 µs | 4.0 MB (20 B/edge) |
| Engine, compact snapshot loaded from disk | 5.43 | loads in 3 ms | 3.4 µs / 9.4 µs | 2.0 MB (11 B/edge) |
| Plain n-gram, order 3 (best on validation) | 7.07 | 26 M tokens/s | 0.6 µs / 2.2 µs | 5.8 MB (125 B/edge) |
| Plain n-gram, order 4 | 8.85 | 6.9 M tokens/s | 0.9 µs / 4.4 µs | 22.7 MB (179 B/edge) |
| PyTorch Transformer (4 layers, d=128, 0.83 M params, 8 min, 10 threads) | **4.51** | 18.6 k tokens/s | 5.1 ms / 10 ms (128-char context), 2.2 ms / 3.0 ms (5-char) | 3.2 MB of weights only |

### Word level (engine and n-gram only)

| model | test perplexity | train speed | query p50 / p99 | memory |
|---|---|---|---|---|
| Engine, hash-map graph (order 2) | 181.6 | 4.0 M tokens/s | 9.1 µs / 118 µs | 11.2 MB |
| Engine, compact snapshot | 181.6 | loads in 4 ms | 8.3 µs / 125 µs | 3.3 MB |
| Plain n-gram, order 1 (best on validation) | 1174 | 14 M tokens/s | 24 µs / 286 µs | 9.5 MB |

Word and character perplexities are not comparable. There is no word-level Transformer.

### Reading the results

- The Transformer has the best perplexity (4.51 against 5.43). It is one configuration, one seed, untuned.
- The engine beats the plain n-gram (add-one smoothing, no back-off, a weak baseline) on perplexity, but the n-gram is
  about 6x faster to train and 3-5x faster to query, because it does one lookup per token and the engine does up to five.
- The engine's query latency is microseconds against milliseconds for the Transformer. The memory column is not like for like:
  the Transformer figure is weights only.
- Perplexity is best at order 4 on validation (5.13) and rises at higher orders (6.05 at order 8). Plain absolute discounting
  gives too much weight to rare long contexts.
- The hybrid graph is slower than the hash map at this size; its memory saving is modest (20 against 34 B/edge).
  Compaction runs synchronously (about 27 ms for 194 k edges).

### Query optimization

A compact-graph query is dominated by finding the state (hashing the context takes about 5 ns). A bucket index,
a small table over the top bits of the key, makes the state search shorter:

| | before | after |
|---|---|---|
| find a state | 119 ns | 42 ns |
| `probability` | 549 ns | 206 ns |
| `top_k(5)` | 1.3-1.6x faster (absolute times varied between runs) | |

## Limitations

- States are keyed by a 64-bit hash with no collision check: about a 1 in 10 million chance of any clash at 2 million states.
- No memory-mapped loading: `load` reads the file into memory. The snapshot is machine byte order and has no checksum.
- `top_k` and `sample` are approximate for states with many edges (each context offers its 32 or 4k most frequent edges).
  `probability` and `perplexity` are exact.
- `Model` does not validate that token ids are below `vocab_size` or that the discount is in (0, 1).
- Counts are 32-bit and saturate. The graph only grows; there is no pruning or forgetting.
- Character level is byte level, so a non-ASCII UTF-8 character is several tokens.
- Not thread-safe; compaction is not done in the background.
- The command line `train --holdout` fits the vocabulary on all the text, including the held-out part. The command line tool has no tests.
- The Transformer is scored with at least 64 characters of context (the engine sees at most 4) and on one token fewer.
- AddressSanitizer has not been run on this code, and the CI workflow (`.github/workflows/ci.yml`) has not run yet.
  The tests pass with MSVC and under UBSan (Clang); GCC has not been tried.

## Next

1. Kneser-Ney smoothing so higher orders help.
2. Memory-mapped snapshot loading, with a checksum and byte-order field in the header.
3. Input validation, and a fingerprint in each state to detect hash collisions.
4. Background compaction; a larger corpus to test the hybrid layout.
5. A tuned, multi-seed Transformer baseline with equal thread count.

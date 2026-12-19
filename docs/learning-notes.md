# Learning notes: the C++ in this project, milestone by milestone

These notes are for reading the code with a Python/embedded-C++ background. Each section lists the
concepts that are new in that milestone and where to see them in the code. Delete this file if you
don't want it in your repo; nothing depends on it.

---

## Milestone 1: skeleton, CMake, GoogleTest, tokenizer

**Headers and source files.** `include/ssg/tokenizer.hpp` is the *interface* (what a class offers),
`src/tokenizer.cpp` is the *implementation*. `#pragma once` stops a header from being included twice.
Everything lives in `namespace ssg` so our names (`Graph`, `Edge`) can't clash with other libraries.

**RAII (Resource Acquisition Is Initialization).** An object acquires a resource in its constructor
and releases it in its destructor, so you never write `close()` or `free()` by hand.
- `std::ifstream in(path)` in `Tokenizer::load` closes the file when `in` goes out of scope,
  even if an exception is thrown halfway through.
- `std::unique_ptr<Tokenizer>` owns a heap object and deletes it automatically.
- `TempFile` in `tests/test_helpers.hpp` deletes its file in the destructor.
This is the C++ replacement for `try/finally` and for manual `malloc`/`free` from embedded C.

**Inheritance and virtual functions.** `Tokenizer` is an abstract base class (`split` and `join` are
`= 0`, "pure virtual"). `CharTokenizer` and `WordTokenizer` `override` them. The base class calls
`split()` and the right subclass version runs (runtime polymorphism). Two rules to remember:
the base class destructor must be `virtual` (otherwise deleting through a base pointer leaks the
subclass part), and `override` makes the compiler check that you really override something.

**`const`.** `const std::string& text` means "I only look at it, I don't copy it, I don't change it".
Member functions marked `const` promise not to change the object. Prefer passing big things by
`const&`, small things (ints, ids) by value.

**Exceptions.** `throw std::runtime_error("...")` for things that can fail at runtime (a missing file),
`std::invalid_argument` for caller mistakes. The CLI catches them in `main`.

**STL containers used.** `std::vector` (growable array, like a Python list but contiguous in memory),
`std::unordered_map` (hash map, like a dict), `std::string`.

**CMake in 60 seconds** (`CMakeLists.txt`). A *target* is something you build (`add_library(ssg ...)`,
`add_executable(...)`). `target_include_directories(... PUBLIC include)` says "anyone linking to ssg
also gets this include folder". `target_link_libraries` links targets together.
`FetchContent` downloads GoogleTest at configure time, so there's nothing to install.
`gtest_discover_tests` turns every `TEST(...)` into a separate `ctest` test.

**GoogleTest.** `TEST(Suite, Name) { ... }`. `EXPECT_*` records a failure and keeps going, `ASSERT_*`
stops the test (use it when the rest of the test would crash after a failure, e.g. indexing `ids[2]`).

---

## Milestone 2: graph store and online update

**`struct` for plain data.** `Edge {token, count}` is just two numbers. `static_assert(sizeof(Edge) == 8)`
is a compile-time check: we write edges to disk as raw bytes, so the size must never silently change.

**Keys instead of vectors.** A state is a context (up to N tokens). Instead of using a
`std::vector<TokenId>` as the map key (slow and memory hungry), `make_key` hashes the context to one
`uint64_t`. Trade-off: two different contexts *could* hash to the same key. With 64 bits the chance
is about n^2 / 2^65; for 2 million states that is around 1 in 10 million for the whole model. The
README lists it as a limitation.

**Sorted vector + binary search.** Each state keeps its edges in a `std::vector<Edge>` sorted by token.
`std::lower_bound` finds a token in O(log n); `vector::insert` keeps the order. The comparison is a
*lambda*: `[](const Edge& e, TokenId t) { return e.token < t; }`, a small unnamed function.
Why not a hash map per state? Most states have 1-3 edges; a vector is far smaller and faster there.

**`operator[]` on `unordered_map` inserts.** `State& state = states_[key];` creates an empty `State` if the
key is missing and returns a *reference* (an alias, not a copy). That's why `add()` can be one short line.

**Unsigned overflow wraps around** (it is defined behaviour for unsigned types, undefined for signed).
`add_saturating` stops counts at 2^32-1 instead of wrapping to 0.

**Why the update is "near constant time".** `Model::learn` does `max_order + 1` hash-map updates,
independent of how much data the model already holds. Inserting a *new* edge into a state's sorted
vector costs O(edges in that state) for the shift, but that only happens when the edge is new, and
big states (the empty context has ~65 edges) are tiny compared to everything else.

---

## Milestone 3: query, back-off, smoothing, perplexity

**Templates.** `template <class G> class Model` is a *recipe*: the compiler writes a separate `Model`
class for every `G` you use (`Model<Graph>`, `Model<HybridGraph>`, `Model<CompactGraph>`). `G` has no
declared interface; it just has to have the functions `Model` calls (`lookup`, `add`, ...), checked at
compile time ("duck typing", like Python but with errors before you run). Member functions of a template
are only compiled if used, which is why `Model<CompactGraph>` works even though `CompactGraph` has no `add`.
Template code must live in the header (the compiler needs to see it where it is used).

**Move semantics.** `Model(G graph, ...) : graph_(std::move(graph))`. The parameter `graph` is a copy or,
if the caller passed a temporary (`Model<Graph>(Graph(5), 65)`), no copy at all. `std::move` doesn't move
anything; it is a cast that says "I'm done with this variable, you may steal its insides". For
`std::vector` and `unordered_map`, "stealing" means taking over the heap pointer: O(1) instead of
copying millions of edges. Moved-from objects are valid but unspecified: don't use them afterwards.

**The back-off idea.** A longer context is more specific but has seen less data. If the context
`"to be or "` was never seen, we use `"o be or "`, then shorter, down to the empty context.
- *Stupid backoff*: use the longest context that has seen the token, multiply by 0.4 per step.
  Fast, but the scores don't add up to 1, so it is not a real probability.
- *Interpolated absolute discounting* (default): every state gives away a fixed `D = 0.75` from each
  count and passes that mass to the shorter context. We compute from order 0 upward:
  `p = (count - D) / total + (D * distinct / total) * p_lower`. The probabilities sum to exactly 1
  (there is a unit test for that), so perplexity is meaningful.

**Perplexity** is `exp(average of -ln p(correct token))`. "On average the model is as unsure as if it were
choosing between `perplexity` equally likely tokens." An untrained model has perplexity = vocabulary size
(test: `PerplexityOfUntrainedModelEqualsVocabularySize`). We add logs instead of multiplying
probabilities, otherwise the product underflows to 0.

**`<random>`.** `std::mt19937` is the random engine, `std::discrete_distribution` draws an index with
given weights. Passing the engine in (instead of a global) keeps results reproducible with a seed.

**`if constexpr`** (in `benchmarks/report.cpp`) is a compile-time `if`: the branch that doesn't apply to
`G` isn't even compiled.

---

## Milestone 4: benchmarks

- `std::chrono::steady_clock` for timing (never `system_clock`, which can jump).
- Percentiles: sort the per-query times, p50 = middle, p99 = the value 99% of the way up.
  The mean hides the slow tail, p99 shows it.
- Always benchmark a **Release** build. Debug is often 10x slower and tells you nothing.
- `benchmark::DoNotOptimize` stops the compiler from deleting code whose result is unused.
- Memory is measured in a **fresh process** per variant. A process that has already built and freed a big
  model keeps those pages, so the next measurement would be wrong.

---

## Milestone 5: merge and persistence

**Binary files.** `write_pod` / `read_array` in `binary_io.hpp` copy raw bytes with `reinterpret_cast`.
That is only safe for *trivially copyable* types (plain numbers and structs of numbers), which the
`static_assert` checks. The file is in the machine's byte order (little-endian on x86 and ARM).

**Never trust a file.** `CompactGraph::load` first compares the sizes in the header with the real file size
(so a corrupt header can't make us allocate 100 GB), then checks the keys are strictly increasing, the
offsets increase, and the edges within a state are sorted. After that, every later lookup is safe.
There are tests that flip bytes in a saved file.

**Merge** adds the counts of two graphs. It is only meaningful if both were trained with the same
tokenizer vocabulary (the CLI checks this). The test `MergedGraphsEqualOneGraphTrainedOnBothParts`
shows the merged graph is *identical* to training one model on both texts (with `reset_history()`
between them, so no context crosses the seam).

---

## Milestone 6: compact layout and one profiled optimization

**CSR (compressed sparse row).** Instead of one small heap allocation per state, all edges of all
states sit in one big array, and `offsets[i] .. offsets[i+1]` says which part belongs to state `i`.
No pointers, no allocator overhead, and edges that are read together are stored together (cache friendly).
The price: you can't insert. So `HybridGraph` keeps a small hash map for new data and merges it in
("compaction") when it gets big, using a merge of two sorted lists, the same step as in merge sort.

**Amortized cost.** Compaction copies the whole base, which is expensive, so we only do it when the
delta has at least half as many edges as the base. Then each edge is copied O(1) times on average.

**Move assignment.** `base_ = CompactGraph::build(base_, delta_);` builds a new object, then *moves*
it into `base_`, releasing the old arrays. `delta_ = Graph(...)` does the same for the delta.

See the README for the measured before/after of the bucket-index optimization.

---

## Milestone 7: sanitizers and CI

- **AddressSanitizer (ASan)** instruments memory accesses and aborts with a report on out-of-bounds reads,
  use-after-free and double free. **UBSan** catches undefined behaviour such as signed overflow or
  bad shifts. Both slow the program ~2-3x, so they are a separate build: `-DSSG_SANITIZE=ON`.
  (MSVC only has ASan.)
- **CI** (`.github/workflows/ci.yml`) builds and runs the tests on Linux, macOS and Windows for every
  push, plus a Debug+ASan+UBSan job on Linux.

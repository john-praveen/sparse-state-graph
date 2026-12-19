// Google Benchmark micro-benchmarks. Run:  ssg_micro_bench [--benchmark_filter=Query]
//
// They use data/tinyshakespeare.txt if it exists (run benchmarks/get_data.py), otherwise a
// made-up text of random "words", so the benchmarks also work on a fresh checkout.
#include <benchmark/benchmark.h>

#include <fstream>
#include <random>
#include <sstream>
#include <type_traits>

#include "ssg/compact_graph.hpp"
#include "ssg/hybrid_graph.hpp"
#include "ssg/model.hpp"
#include "ssg/tokenizer.hpp"
#include "ssg/util.hpp"

using namespace ssg;

namespace {

constexpr std::size_t kOrder = 5;

std::string make_text() {
    std::ifstream in("data/tinyshakespeare.txt", std::ios::binary);
    if (in) {
        std::stringstream buffer;
        buffer << in.rdbuf();
        return buffer.str().substr(0, 1000000);
    }
    // Fallback: random "words" of 2-8 letters, 150 of them, picked at random.
    std::mt19937 rng(1);
    std::vector<std::string> words;
    for (int i = 0; i < 150; ++i) {
        std::string word;
        for (int len = 2 + static_cast<int>(rng() % 7); len > 0; --len) word += static_cast<char>('a' + rng() % 26);
        words.push_back(word);
    }
    std::string text;
    while (text.size() < 1000000) text += words[rng() % words.size()] + ' ';
    return text;
}

// The shared test material, built once: the token stream and some query contexts.
struct Material {
    std::size_t vocab = 0;
    std::vector<TokenId> train;
    std::vector<std::vector<TokenId>> contexts;
    Graph graph{kOrder};
    CompactGraph compact{kOrder};
    CompactGraph compact_no_index{kOrder};
    HybridGraph hybrid{kOrder};
};

Material& material() {
    static Material instance = [] {
        Material m;
        CharTokenizer tokenizer;
        std::string text = make_text();
        tokenizer.fit(text);
        m.vocab = tokenizer.vocab_size();
        m.train = tokenizer.encode(text);

        Model<Graph> graph_model(Graph(kOrder), m.vocab);
        graph_model.learn_all(m.train);
        m.graph = std::move(graph_model.graph());
        m.compact = CompactGraph::from_graph(m.graph);
        m.compact_no_index = CompactGraph::from_graph(m.graph);
        m.compact_no_index.set_use_bucket_index(false);

        // Trained through the hybrid with its default settings, so it ends up with a base and a delta.
        Model<HybridGraph> hybrid_model(HybridGraph(kOrder, 100000), m.vocab);
        hybrid_model.learn_all(m.train);
        m.hybrid = std::move(hybrid_model.graph());

        for (std::size_t i = kOrder; i + 1 < m.train.size() && m.contexts.size() < 20000; i += 47) {
            m.contexts.emplace_back(m.train.begin() + static_cast<std::ptrdiff_t>(i - kOrder),
                                    m.train.begin() + static_cast<std::ptrdiff_t>(i));
        }
        return m;
    }();
    return instance;
}

// Picks the graph variant by number so the same benchmark body can run on all of them.
template <class F>
void with_graph(int variant, F&& run) {
    Material& m = material();
    switch (variant) {
        case 0: run(m.graph); break;
        case 1: run(m.compact); break;
        case 2: run(m.compact_no_index); break;
        default: run(m.hybrid); break;
    }
}
const char* kVariantNames[] = {"hashmap", "compact", "compact_no_index", "hybrid"};

// ---------------------------------------------------------------- learning

template <class G>
void BM_Learn(benchmark::State& state) {
    Material& m = material();
    std::size_t order = static_cast<std::size_t>(state.range(0));
    for (auto _ : state) {
        Model<G> model(G(order), m.vocab);
        model.learn_all(m.train);
        benchmark::DoNotOptimize(model.graph());
    }
    state.SetItemsProcessed(static_cast<int64_t>(state.iterations() * m.train.size()));
}
BENCHMARK_TEMPLATE(BM_Learn, Graph)->Arg(3)->Arg(5)->Arg(8)->Unit(benchmark::kMillisecond);
BENCHMARK_TEMPLATE(BM_Learn, HybridGraph)->Arg(5)->Unit(benchmark::kMillisecond);

void BM_BuildCompactSnapshot(benchmark::State& state) {
    Material& m = material();
    for (auto _ : state) benchmark::DoNotOptimize(CompactGraph::from_graph(m.graph));
    state.SetItemsProcessed(static_cast<int64_t>(state.iterations() * m.graph.num_edges()));
}
BENCHMARK(BM_BuildCompactSnapshot)->Unit(benchmark::kMillisecond);

// ----------------------------------------------------------------- queries

void BM_Probability(benchmark::State& state) {
    Material& m = material();
    state.SetLabel(kVariantNames[state.range(0)]);
    with_graph(static_cast<int>(state.range(0)), [&](const auto& graph) {
        using G = std::decay_t<decltype(graph)>;
        Model<G> model(graph, m.vocab);
        std::size_t i = 0;
        for (auto _ : state) {
            const auto& context = m.contexts[i++ % m.contexts.size()];
            benchmark::DoNotOptimize(model.probability(context, 3));
        }
    });
}
BENCHMARK(BM_Probability)->DenseRange(0, 3);

void BM_TopK5(benchmark::State& state) {
    Material& m = material();
    state.SetLabel(kVariantNames[state.range(0)]);
    with_graph(static_cast<int>(state.range(0)), [&](const auto& graph) {
        using G = std::decay_t<decltype(graph)>;
        Model<G> model(graph, m.vocab);
        std::size_t i = 0;
        for (auto _ : state) {
            benchmark::DoNotOptimize(model.top_k(m.contexts[i++ % m.contexts.size()], 5));
        }
    });
}
BENCHMARK(BM_TopK5)->DenseRange(0, 3);

// -------------------------------------------- where does a query spend its time?
// A query is: hash the context -> find the state -> read the edges. Timing the pieces alone
// shows which one is worth optimizing.

void BM_Part_MakeKey(benchmark::State& state) {
    Material& m = material();
    std::size_t i = 0;
    for (auto _ : state) {
        const auto& context = m.contexts[i++ % m.contexts.size()];
        benchmark::DoNotOptimize(make_key(context.data(), context.size()));
    }
}
BENCHMARK(BM_Part_MakeKey);

void BM_Part_FindState(benchmark::State& state) {
    Material& m = material();
    state.SetLabel(kVariantNames[state.range(0)]);
    std::vector<StateKey> keys;
    for (const auto& context : m.contexts) keys.push_back(make_key(context.data(), context.size()));
    with_graph(static_cast<int>(state.range(0)), [&](const auto& graph) {
        std::size_t i = 0;
        StateInfo info;
        for (auto _ : state) {
            benchmark::DoNotOptimize(graph.lookup(keys[i++ % keys.size()], 3, info));
        }
    });
}
BENCHMARK(BM_Part_FindState)->DenseRange(0, 3);

}  // namespace

BENCHMARK_MAIN();

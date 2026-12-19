// Benchmark report on a text file (TinyShakespeare). One run = one variant, printed as one JSON
// line, so that benchmarks/run_all.py can run every variant in a fresh process. That matters
// for the memory numbers: a process that has already built a big model reports misleading
// memory for the next one.
//
//   ssg_report --variant tune|hashmap|hybrid|compact|naive --data FILE [options]
//
// Data split: the text is cut into train | validation | test = 80% | 10% | 10%.
//   tune   : trains on 80%, scores on the validation 10% to pick the order and discount.
//   others : train on the first 90% (train + validation) and score on the last 10% (test).
#define NOMINMAX
#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#endif
#ifdef __linux__
#include <unistd.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "naive_ngram.hpp"
#include "ssg/compact_graph.hpp"
#include "ssg/graph.hpp"
#include "ssg/hybrid_graph.hpp"
#include "ssg/model.hpp"
#include "ssg/tokenizer.hpp"
#include "ssg/util.hpp"

using namespace ssg;
using Clock = std::chrono::steady_clock;

namespace {

double seconds_since(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

// Memory the process currently uses (resident / working set), in bytes. 0 if unknown.
std::size_t current_rss_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS counters;
    if (GetProcessMemoryInfo(GetCurrentProcess(), &counters, sizeof(counters))) return counters.WorkingSetSize;
    return 0;
#elif defined(__linux__)
    std::ifstream statm("/proc/self/statm");
    std::size_t total_pages = 0, resident_pages = 0;
    statm >> total_pages >> resident_pages;
    return resident_pages * static_cast<std::size_t>(sysconf(_SC_PAGESIZE));
#else
    return 0;
#endif
}

struct Args {
    std::string variant;
    std::string data = "data/tinyshakespeare.txt";
    std::string tokenizer = "char";
    std::size_t order = 5;
    double discount = 0.75;
    std::size_t queries = 20000;
    std::string save_graph;  // hashmap variant: also write the snapshot here
    std::string graph_file;  // compact variant: read the snapshot from here
    bool bucket_index = true;
};

Args parse_args(int argc, char** argv) {
    Args args;
    for (int i = 1; i < argc; ++i) {
        std::string name = argv[i];
        if (name == "--no-bucket-index") {
            args.bucket_index = false;
            continue;
        }
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + name);
        std::string value = argv[++i];
        if (name == "--variant") args.variant = value;
        else if (name == "--data") args.data = value;
        else if (name == "--tokenizer") args.tokenizer = value;
        else if (name == "--order") args.order = std::stoul(value);
        else if (name == "--discount") args.discount = std::stod(value);
        else if (name == "--queries") args.queries = std::stoul(value);
        else if (name == "--save-graph") args.save_graph = value;
        else if (name == "--graph") args.graph_file = value;
        else throw std::invalid_argument("unknown option " + name);
    }
    return args;
}

struct Data {
    std::unique_ptr<Tokenizer> tokenizer;
    std::vector<TokenId> train;
    std::vector<TokenId> eval;  // validation tokens when tuning, test tokens otherwise
};

Data load_data(const Args& args, bool tuning) {
    std::string text = read_text_file(args.data);
    std::size_t train_end = static_cast<std::size_t>(text.size() * (tuning ? 0.8 : 0.9));
    std::size_t eval_end = static_cast<std::size_t>(text.size() * (tuning ? 0.9 : 1.0));

    Data data;
    data.tokenizer = make_tokenizer(args.tokenizer);
    std::string train_text = text.substr(0, train_end);
    data.tokenizer->fit(train_text);  // the vocabulary only ever sees training text
    data.train = data.tokenizer->encode(train_text);
    data.eval = data.tokenizer->encode(text.substr(train_end, eval_end - train_end));
    return data;
}

// ------------------------------------------------------------------ latency

struct Latency {
    double p50_us = 0, p99_us = 0, mean_us = 0;
};

// Times query(context) for `count` contexts taken evenly from the evaluation tokens.
// The context vectors are built before the clock starts.
template <class Query>
Latency measure_latency(const std::vector<TokenId>& tokens, std::size_t order, std::size_t count, Query query) {
    std::vector<std::vector<TokenId>> contexts;
    std::size_t stride = std::max<std::size_t>(1, tokens.size() / count);
    for (std::size_t i = order; i < tokens.size() && contexts.size() < count; i += stride) {
        contexts.emplace_back(tokens.begin() + static_cast<std::ptrdiff_t>(i - order),
                              tokens.begin() + static_cast<std::ptrdiff_t>(i));
    }
    for (const auto& context : contexts) query(context);  // warm-up pass

    std::vector<double> micros;
    micros.reserve(contexts.size());
    for (const auto& context : contexts) {
        auto start = Clock::now();
        query(context);
        micros.push_back(seconds_since(start) * 1e6);
    }
    std::sort(micros.begin(), micros.end());

    Latency result;
    double sum = 0;
    for (double m : micros) sum += m;
    result.mean_us = sum / static_cast<double>(micros.size());
    result.p50_us = micros[micros.size() / 2];
    result.p99_us = micros[std::min(micros.size() - 1, micros.size() * 99 / 100)];
    return result;
}

// ------------------------------------------------------------------- output

struct Result {
    std::string variant;
    std::string tokenizer;
    std::size_t order = 0;
    double discount = 0;
    std::size_t train_tokens = 0;
    double train_seconds = 0;  // or load time for the compact variant
    std::size_t states = 0, edges = 0;
    std::size_t formula_bytes = 0;  // memory_bytes() of the graph (0 = not available)
    std::size_t rss_delta_bytes = 0;
    double perplexity = 0;
    std::size_t vocab = 0;
    Latency latency;
};

void print_json(const Result& r) {
    double edges = r.edges ? static_cast<double>(r.edges) : 1.0;
    std::printf(
        "{\"variant\":\"%s\",\"tokenizer\":\"%s\",\"order\":%zu,\"discount\":%.2f,\"vocab\":%zu,"
        "\"train_tokens\":%zu,\"seconds\":%.3f,\"tokens_per_s\":%.0f,\"states\":%zu,\"edges\":%zu,"
        "\"formula_bytes_per_edge\":%.1f,\"rss_bytes_per_edge\":%.1f,\"rss_mb\":%.1f,"
        "\"perplexity\":%.4f,\"p50_us\":%.2f,\"p99_us\":%.2f,\"mean_us\":%.2f}\n",
        r.variant.c_str(), r.tokenizer.c_str(), r.order, r.discount, r.vocab, r.train_tokens,
        r.train_seconds, r.train_seconds > 0 ? r.train_tokens / r.train_seconds : 0.0, r.states, r.edges,
        r.formula_bytes / edges, r.rss_delta_bytes / edges, r.rss_delta_bytes / 1048576.0, r.perplexity,
        r.latency.p50_us, r.latency.p99_us, r.latency.mean_us);
}

// Fills the parts of a Result that are the same for every engine variant.
template <class G>
void evaluate_engine(Model<G>& model, const Data& data, const Args& args, Result& result) {
    model.set_discount(args.discount);
    result.perplexity = model.perplexity(data.eval);
    result.latency = measure_latency(data.eval, args.order, args.queries,
                                     [&model](const std::vector<TokenId>& context) {
                                         volatile std::size_t sink = model.top_k(context, 5).size();
                                         (void)sink;
                                     });
}

// ----------------------------------------------------------------- variants

// Tries every order and discount on the validation text and reports the best ones.
int run_tune(const Args& args) {
    Data data = load_data(args, /*tuning=*/true);
    std::size_t max_order = args.tokenizer == "word" ? 4 : 9;
    std::fprintf(stderr, "tuning on %zu train / %zu validation tokens\n", data.train.size(), data.eval.size());

    double best_ppl = 1e300, best_discount = 0;
    std::size_t best_order = 0;
    for (std::size_t order = 1; order <= max_order; ++order) {
        Model<Graph> model(Graph(order), data.tokenizer->vocab_size());
        model.learn_all(data.train);
        for (double discount : {0.6, 0.75, 0.9}) {
            model.set_discount(discount);
            double ppl = model.perplexity(data.eval);
            std::fprintf(stderr, "  engine order %zu discount %.2f: validation perplexity %.3f\n", order, discount, ppl);
            if (ppl < best_ppl) { best_ppl = ppl; best_order = order; best_discount = discount; }
        }
    }

    double naive_best = 1e300;
    std::size_t naive_order = 0;
    for (std::size_t order = 1; order <= (args.tokenizer == "word" ? 3 : 6); ++order) {
        NaiveNgram naive(order, data.tokenizer->vocab_size());
        naive.learn(data.train);
        double ppl = naive.perplexity(data.eval);
        std::fprintf(stderr, "  naive  order %zu: validation perplexity %.3f\n", order, ppl);
        if (ppl < naive_best) { naive_best = ppl; naive_order = order; }
    }
    std::printf("{\"variant\":\"tune\",\"tokenizer\":\"%s\",\"best_order\":%zu,\"best_discount\":%.2f,"
                "\"best_validation_perplexity\":%.4f,\"naive_best_order\":%zu,\"naive_validation_perplexity\":%.4f}\n",
                args.tokenizer.c_str(), best_order, best_discount, best_ppl, naive_order, naive_best);
    return 0;
}

template <class G>
int run_engine(const Args& args, G graph, const char* name) {
    Data data = load_data(args, false);
    Result result;
    result.variant = name;
    result.tokenizer = args.tokenizer;
    result.order = args.order;
    result.discount = args.discount;
    result.vocab = data.tokenizer->vocab_size();
    result.train_tokens = data.train.size();

    std::size_t rss_before = current_rss_bytes();
    Model<G> model(std::move(graph), data.tokenizer->vocab_size());
    auto start = Clock::now();
    model.learn_all(data.train);
    result.train_seconds = seconds_since(start);
    result.rss_delta_bytes = current_rss_bytes() - std::min(rss_before, current_rss_bytes());

    result.edges = model.graph().num_edges();
    result.formula_bytes = model.graph().memory_bytes();
    evaluate_engine(model, data, args, result);
    if constexpr (std::is_same<G, Graph>::value) {  // only the plain graph can report states / be saved
        result.states = model.graph().num_states();
        if (!args.save_graph.empty()) model.graph().save(args.save_graph);
    }
    print_json(result);
    return 0;
}

int run_compact(const Args& args) {
    if (args.graph_file.empty()) throw std::invalid_argument("--graph is required for the compact variant");
    Data data = load_data(args, false);
    Result result;
    result.variant = args.bucket_index ? "compact" : "compact-no-index";
    result.tokenizer = args.tokenizer;
    result.discount = args.discount;
    result.vocab = data.tokenizer->vocab_size();
    result.train_tokens = data.train.size();

    std::size_t rss_before = current_rss_bytes();
    auto start = Clock::now();
    CompactGraph graph = CompactGraph::load(args.graph_file);
    result.train_seconds = seconds_since(start);  // here: the time to load the snapshot
    result.rss_delta_bytes = current_rss_bytes() - std::min(rss_before, current_rss_bytes());
    graph.set_use_bucket_index(args.bucket_index);

    Args with_order = args;
    with_order.order = graph.max_order();
    result.order = graph.max_order();
    result.states = graph.num_states();
    result.edges = graph.num_edges();
    result.formula_bytes = graph.memory_bytes();

    Model<CompactGraph> model(std::move(graph), data.tokenizer->vocab_size());
    evaluate_engine(model, data, with_order, result);
    print_json(result);
    return 0;
}

int run_naive(const Args& args) {
    Data data = load_data(args, false);
    Result result;
    result.variant = "naive-n" + std::to_string(args.order);
    result.tokenizer = args.tokenizer;
    result.order = args.order;
    result.vocab = data.tokenizer->vocab_size();
    result.train_tokens = data.train.size();

    std::size_t rss_before = current_rss_bytes();
    NaiveNgram model(args.order, data.tokenizer->vocab_size());
    auto start = Clock::now();
    model.learn(data.train);
    result.train_seconds = seconds_since(start);
    result.rss_delta_bytes = current_rss_bytes() - std::min(rss_before, current_rss_bytes());
    result.states = model.num_states();
    result.edges = model.num_edges();

    result.perplexity = model.perplexity(data.eval);
    result.latency = measure_latency(data.eval, args.order, args.queries, [&model](const std::vector<TokenId>& context) {
        volatile std::size_t sink = model.top_k(context.data(), context.size(), 5).size();
        (void)sink;
    });
    print_json(result);
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        Args args = parse_args(argc, argv);
        if (args.variant == "tune") return run_tune(args);
        if (args.variant == "hashmap") return run_engine(args, Graph(args.order), "hashmap");
        if (args.variant == "hybrid") return run_engine(args, HybridGraph(args.order), "hybrid");
        if (args.variant == "compact") return run_compact(args);
        if (args.variant == "naive") return run_naive(args);
        std::fprintf(stderr, "usage: ssg_report --variant tune|hashmap|hybrid|compact|naive --data FILE\n"
                             "       [--tokenizer char|word] [--order N] [--discount D] [--queries N]\n"
                             "       [--save-graph FILE] [--graph FILE] [--no-bucket-index]\n");
        return 2;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "error: %s\n", error.what());
        return 1;
    }
}

// Command line tool: train a model on a text file, evaluate it, generate text, merge models.
#include <chrono>
#include <cstdlib>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <string>

#include "ssg/graph.hpp"
#include "ssg/model.hpp"
#include "ssg/tokenizer.hpp"
#include "ssg/util.hpp"

using namespace ssg;

namespace {

const char kUsage[] =
    "usage:\n"
    "  ssg train <text-file> <model> [--tokenizer char|word] [--order N] [--holdout F] [--vocab <model>]\n"
    "  ssg eval <model> <text-file>\n"
    "  ssg generate <model> [--prompt TEXT] [--length N] [--seed S]\n"
    "  ssg merge <model-a> <model-b> <output-model>\n"
    "  ssg info <model>\n"
    "\n"
    "A <model> is a name; files <model>.graph and <model>.vocab are written next to it.\n"
    "Models that you merge must share one vocabulary: train the second one with --vocab <first>.\n";

// Options that look like "--name value".
using Options = std::map<std::string, std::string>;

Options parse_options(int argc, char** argv, int first) {
    Options options;
    for (int i = first; i < argc; i += 2) {
        std::string name = argv[i];
        if (name.rfind("--", 0) != 0 || i + 1 >= argc) throw std::invalid_argument("bad option: " + name);
        options[name.substr(2)] = argv[i + 1];
    }
    return options;
}

std::string option(const Options& options, const std::string& name, const std::string& fallback) {
    auto found = options.find(name);
    return found == options.end() ? fallback : found->second;
}

std::string graph_path(const std::string& model) { return model + ".graph"; }
std::string vocab_path(const std::string& model) { return model + ".vocab"; }

int train(int argc, char** argv) {
    if (argc < 4) throw std::invalid_argument("train needs <text-file> <model>");
    std::string text = read_text_file(argv[2]);
    std::string model_name = argv[3];
    Options options = parse_options(argc, argv, 4);

    std::size_t order = std::stoul(option(options, "order", "5"));
    double holdout = std::stod(option(options, "holdout", "0"));

    std::unique_ptr<Tokenizer> tokenizer;
    if (options.count("vocab")) {
        tokenizer = Tokenizer::load(vocab_path(options["vocab"]));
    } else {
        tokenizer = make_tokenizer(option(options, "tokenizer", "char"));
        tokenizer->fit(text);
    }

    Split split = split_train_test(tokenizer->encode(text), holdout);
    Model<Graph> model(Graph(order), tokenizer->vocab_size());

    auto start = std::chrono::steady_clock::now();
    model.learn_all(split.train);
    double seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    std::cout << "trained on " << split.train.size() << " tokens in " << seconds << " s ("
              << static_cast<long long>(split.train.size() / seconds) << " tokens/s)\n"
              << "states: " << model.graph().num_states() << ", edges: " << model.graph().num_edges() << "\n";
    if (!split.test.empty()) {
        std::cout << "held-out perplexity (" << split.test.size() << " tokens): " << model.perplexity(split.test) << "\n";
    }

    model.graph().save(graph_path(model_name));
    tokenizer->save(vocab_path(model_name));
    std::cout << "saved " << graph_path(model_name) << " and " << vocab_path(model_name) << "\n";
    return 0;
}

int eval(int argc, char** argv) {
    if (argc != 4) throw std::invalid_argument("eval needs <model> <text-file>");
    std::unique_ptr<Tokenizer> tokenizer = Tokenizer::load(vocab_path(argv[2]));
    Model<Graph> model(Graph::load(graph_path(argv[2])), tokenizer->vocab_size());

    std::vector<TokenId> tokens = tokenizer->encode(read_text_file(argv[3]));
    std::cout << "perplexity over " << tokens.size() << " tokens: " << model.perplexity(tokens) << "\n";
    return 0;
}

int generate(int argc, char** argv) {
    if (argc < 3) throw std::invalid_argument("generate needs <model>");
    Options options = parse_options(argc, argv, 3);
    std::unique_ptr<Tokenizer> tokenizer = Tokenizer::load(vocab_path(argv[2]));
    Model<Graph> model(Graph::load(graph_path(argv[2])), tokenizer->vocab_size());

    std::vector<TokenId> tokens = tokenizer->encode(option(options, "prompt", ""));
    std::size_t length = std::stoul(option(options, "length", "300"));
    std::mt19937 rng(static_cast<unsigned>(std::stoul(option(options, "seed", "1"))));

    for (std::size_t i = 0; i < length; ++i) tokens.push_back(model.sample(tokens, rng));
    std::cout << tokenizer->decode(tokens) << "\n";
    return 0;
}

int merge(int argc, char** argv) {
    if (argc != 5) throw std::invalid_argument("merge needs <model-a> <model-b> <output-model>");
    std::unique_ptr<Tokenizer> vocab_a = Tokenizer::load(vocab_path(argv[2]));
    std::unique_ptr<Tokenizer> vocab_b = Tokenizer::load(vocab_path(argv[3]));
    bool same_vocab = vocab_a->vocab_size() == vocab_b->vocab_size() && vocab_a->kind() == vocab_b->kind();
    for (TokenId id = 0; same_vocab && id < vocab_a->vocab_size(); ++id) {
        same_vocab = vocab_a->token_text(id) == vocab_b->token_text(id);
    }
    if (!same_vocab) throw std::runtime_error("the two models use different vocabularies; train the second with --vocab");

    Graph merged = Graph::load(graph_path(argv[2]));
    merged.merge(Graph::load(graph_path(argv[3])));
    merged.save(graph_path(argv[4]));
    vocab_a->save(vocab_path(argv[4]));
    std::cout << "merged graph: " << merged.num_states() << " states, " << merged.num_edges() << " edges\n";
    return 0;
}

int info(int argc, char** argv) {
    if (argc != 3) throw std::invalid_argument("info needs <model>");
    std::unique_ptr<Tokenizer> tokenizer = Tokenizer::load(vocab_path(argv[2]));
    Graph graph = Graph::load(graph_path(argv[2]));
    std::cout << "tokenizer: " << tokenizer->kind() << ", vocabulary size: " << tokenizer->vocab_size() << "\n"
              << "max order: " << graph.max_order() << ", states: " << graph.num_states()
              << ", edges: " << graph.num_edges() << "\n";
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string command = argc > 1 ? argv[1] : "";
        if (command == "train") return train(argc, argv);
        if (command == "eval") return eval(argc, argv);
        if (command == "generate") return generate(argc, argv);
        if (command == "merge") return merge(argc, argv);
        if (command == "info") return info(argc, argv);
        std::cerr << kUsage;
        return 2;
    } catch (const std::exception& error) {
        std::cerr << "error: " << error.what() << "\n";
        return 1;
    }
}

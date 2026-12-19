// The model: learns from a token stream and predicts the next token.
//
// Model<G> works with any graph store G that offers:
//   max_order(), add(key, token, amount), lookup(key, token, info), for_each_edge(key, f)
// so the same code runs on Graph, HybridGraph and (for queries only) CompactGraph.
#pragma once

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <utility>
#include <vector>

#include "ssg/types.hpp"

namespace ssg {

enum class Smoothing {
    // Interpolated absolute discounting. Gives real probabilities (they sum to 1),
    // so this is the one to use for perplexity. This is the default.
    Discounted,
    // "Stupid backoff": if the longest context has not seen the token, use the next
    // shorter context and multiply by a penalty. Cheap, but the scores do NOT sum to 1.
    StupidBackoff,
};

struct Prediction {
    TokenId token;
    double prob;
};

template <class G>
class Model {
public:
    // The model takes ownership of the graph (it is moved in, not copied).
    // `vocab_size` is the number of token ids; it is used to give unseen tokens a tiny probability.
    Model(G graph, std::size_t vocab_size, Smoothing smoothing = Smoothing::Discounted)
        : graph_(std::move(graph)), vocab_size_(vocab_size), smoothing_(smoothing) {
        if (vocab_size == 0) throw std::invalid_argument("vocab_size must be at least 1");
    }

    G& graph() { return graph_; }
    const G& graph() const { return graph_; }
    std::size_t max_order() const { return graph_.max_order(); }
    std::size_t vocab_size() const { return vocab_size_; }

    // The vocabulary can grow while we learn (see Tokenizer::fit).
    void set_vocab_size(std::size_t n) {
        if (n == 0) throw std::invalid_argument("vocab_size must be at least 1");
        vocab_size_ = n;
    }
    void set_smoothing(Smoothing s) { smoothing_ = s; }
    void set_discount(double d) { discount_ = d; }          // for Discounted, between 0 and 1
    void set_backoff_penalty(double a) { backoff_ = a; }    // for StupidBackoff

    // ---------------------------------------------------------------- learning

    // The online update. Looks at the last few tokens we saw (the history) and adds one
    // to the edge "context -> token" for every context length from 0 up to max_order.
    // The work depends only on max_order, not on how much the model has already learned.
    void learn(TokenId token) {
        std::size_t usable = std::min(history_.size(), max_order());
        for (std::size_t order = 0; order <= usable; ++order) {
            const TokenId* start = history_.data() + (history_.size() - order);
            graph_.add(make_key(start, order), token, 1);
        }
        history_.push_back(token);
        if (history_.size() > max_order()) history_.erase(history_.begin());
    }

    void learn_all(const std::vector<TokenId>& tokens) {
        for (TokenId t : tokens) learn(t);
    }

    // Forget the recent tokens, e.g. when a new, unrelated document starts.
    void reset_history() { history_.clear(); }

    // ----------------------------------------------------------------- queries

    // P(token | context). Only the last max_order tokens of `context` are used.
    double probability(const std::vector<TokenId>& context, TokenId token) const {
        std::size_t len = std::min(context.size(), max_order());
        return score(context.data() + (context.size() - len), len, token);
    }

    // The k most likely next tokens, best first. Only tokens that were seen after the
    // context (or after a shorter version of it) are considered.
    std::vector<Prediction> top_k(const std::vector<TokenId>& context, std::size_t k) const {
        std::size_t len = std::min(context.size(), max_order());
        const TokenId* ctx = context.data() + (context.size() - len);

        std::vector<Prediction> result = predictions(ctx, len, k);
        std::sort(result.begin(), result.end(), [](const Prediction& a, const Prediction& b) {
            return a.prob > b.prob || (a.prob == b.prob && a.token < b.token);
        });
        if (result.size() > k) result.resize(k);
        return result;
    }

    // Draws the next token at random, in proportion to its probability.
    // An untrained model draws uniformly.
    TokenId sample(const std::vector<TokenId>& context, std::mt19937& rng) const {
        std::size_t len = std::min(context.size(), max_order());
        const TokenId* ctx = context.data() + (context.size() - len);

        std::vector<Prediction> candidates = predictions(ctx, len, 8);
        if (candidates.empty()) {
            return std::uniform_int_distribution<TokenId>(0, static_cast<TokenId>(vocab_size_ - 1))(rng);
        }
        std::vector<double> weights;
        for (const Prediction& p : candidates) weights.push_back(p.prob);
        std::discrete_distribution<std::size_t> pick(weights.begin(), weights.end());
        return candidates[pick(rng)].token;
    }

    // ------------------------------------------------------------- evaluation

    // Perplexity = exp(average negative log probability per token). Lower is better.
    // The model does not change. Needs real probabilities, so use Smoothing::Discounted.
    double perplexity(const std::vector<TokenId>& tokens) const {
        if (tokens.empty()) throw std::invalid_argument("perplexity needs at least one token");
        double sum = 0.0;
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            std::size_t len = std::min(i, max_order());
            sum -= std::log(score(tokens.data() + (i - len), len, tokens[i]));
        }
        return std::exp(sum / static_cast<double>(tokens.size()));
    }

    // Like perplexity(), but the model learns each token right after predicting it
    // ("test-then-train"). This measures how well an online learner does on a stream.
    double online_perplexity(const std::vector<TokenId>& tokens) {
        if (tokens.empty()) throw std::invalid_argument("perplexity needs at least one token");
        double sum = 0.0;
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            std::size_t len = std::min(i, max_order());
            sum -= std::log(score(tokens.data() + (i - len), len, tokens[i]));
            learn(tokens[i]);
        }
        return std::exp(sum / static_cast<double>(tokens.size()));
    }

private:
    // `ctx` points at `len` tokens (len <= max_order). The last one is the most recent.
    double score(const TokenId* ctx, std::size_t len, TokenId token) const {
        return smoothing_ == Smoothing::Discounted ? discounted(ctx, len, token)
                                                   : stupid_backoff(ctx, len, token);
    }

    // Start from "every token is equally likely", then refine it with order 0, 1, 2, ...
    // Each state keeps (count - discount) / total of its probability for the tokens it has
    // seen, and hands the rest on to the lower-order estimate that we computed before.
    double discounted(const TokenId* ctx, std::size_t len, TokenId token) const {
        double p = 1.0 / static_cast<double>(vocab_size_);
        for (std::size_t order = 0; order <= len; ++order) {
            StateInfo info;
            if (!graph_.lookup(make_key(ctx + (len - order), order), token, info)) {
                break;  // if this context is unseen, every longer one is unseen too
            }
            double total = info.total;
            double seen = std::max(info.count - discount_, 0.0);
            double left_over = discount_ * info.distinct / total;
            p = seen / total + left_over * p;
        }
        return p;
    }

    // Try the longest context first. If it never saw the token, drop the oldest token
    // of the context and try again, with the score multiplied by `backoff_` each time.
    double stupid_backoff(const TokenId* ctx, std::size_t len, TokenId token) const {
        double penalty = 1.0;
        for (std::size_t drop = 0; drop <= len; ++drop) {
            std::size_t order = len - drop;
            StateInfo info;
            if (graph_.lookup(make_key(ctx + drop, order), token, info) && info.count > 0) {
                return penalty * info.count / info.total;
            }
            penalty *= backoff_;
        }
        return penalty / static_cast<double>(vocab_size_);
    }

    // Tokens worth considering after this context: what was seen after the longest context,
    // then (only if there are fewer than `wanted`) after shorter ones.
    //
    // A context can have thousands of edges (the empty context has one for every word in the
    // vocabulary). Scoring all of them for every query would be very slow, so each context
    // only offers its most frequent edges. This makes top_k / sample approximate when a state
    // has more than that many edges: a rare token that would just have made the top k can be missed.
    std::vector<TokenId> candidates(const TokenId* ctx, std::size_t len, std::size_t wanted) const {
        const std::size_t per_context = std::max<std::size_t>(4 * wanted, 32);
        std::vector<TokenId> found;
        std::vector<std::pair<std::uint32_t, TokenId>> edges;  // (count, token)
        for (std::size_t drop = 0; drop <= len; ++drop) {
            edges.clear();
            graph_.for_each_edge(make_key(ctx + drop, len - drop),
                                 [&edges](TokenId token, std::uint32_t count) { edges.emplace_back(count, token); });
            if (edges.size() > per_context) {
                std::nth_element(edges.begin(), edges.begin() + static_cast<std::ptrdiff_t>(per_context), edges.end(),
                                 [](const auto& a, const auto& b) { return a.first > b.first; });
                edges.resize(per_context);
            }
            for (const auto& edge : edges) found.push_back(edge.second);
            std::sort(found.begin(), found.end());
            found.erase(std::unique(found.begin(), found.end()), found.end());
            if (found.size() >= wanted) break;
        }
        return found;
    }

    std::vector<Prediction> predictions(const TokenId* ctx, std::size_t len, std::size_t wanted) const {
        std::vector<Prediction> result;
        for (TokenId token : candidates(ctx, len, wanted)) {
            result.push_back(Prediction{token, score(ctx, len, token)});
        }
        return result;
    }

    G graph_;
    std::size_t vocab_size_;
    Smoothing smoothing_;
    double discount_ = 0.75;
    double backoff_ = 0.4;
    std::vector<TokenId> history_;  // the last (up to max_order) tokens we learned
};

}  // namespace ssg

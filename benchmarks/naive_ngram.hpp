// The baseline: a plain, textbook n-gram model.
//   - one fixed context length (no back-off to shorter contexts)
//   - add-one (Laplace) smoothing
//   - the obvious data structure: a hash map of hash maps
// It is deliberately simple, so we can see what the engine's extras buy us.
#pragma once

#include <algorithm>
#include <cmath>
#include <string>
#include <unordered_map>
#include <vector>

#include "ssg/model.hpp"
#include "ssg/types.hpp"

class NaiveNgram {
public:
    NaiveNgram(std::size_t order, std::size_t vocab_size) : order_(order), vocab_size_(vocab_size) {}

    void learn(const std::vector<ssg::TokenId>& tokens) {
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            Row& row = rows_[context_key(tokens.data() + i - context_length(i), context_length(i))];
            auto inserted = row.next.emplace(tokens[i], 0u);
            if (inserted.second) ++num_edges_;
            ++inserted.first->second;
            ++row.total;
        }
    }

    std::size_t num_states() const { return rows_.size(); }
    std::size_t num_edges() const { return num_edges_; }

    // P(token | the last `order` tokens), with add-one smoothing.
    double probability(const ssg::TokenId* context, std::size_t length, ssg::TokenId token) const {
        auto found = rows_.find(context_key(context, length));
        double count = 0, total = 0;
        if (found != rows_.end()) {
            total = found->second.total;
            auto edge = found->second.next.find(token);
            if (edge != found->second.next.end()) count = edge->second;
        }
        return (count + 1.0) / (total + static_cast<double>(vocab_size_));
    }

    // The k most frequent tokens seen after this exact context.
    std::vector<ssg::Prediction> top_k(const ssg::TokenId* context, std::size_t length, std::size_t k) const {
        std::vector<ssg::Prediction> result;
        auto found = rows_.find(context_key(context, length));
        if (found == rows_.end()) return result;
        for (const auto& edge : found->second.next) {
            result.push_back({edge.first, probability(context, length, edge.first)});
        }
        std::sort(result.begin(), result.end(), [](const ssg::Prediction& a, const ssg::Prediction& b) {
            return a.prob > b.prob || (a.prob == b.prob && a.token < b.token);
        });
        if (result.size() > k) result.resize(k);
        return result;
    }

    double perplexity(const std::vector<ssg::TokenId>& tokens) const {
        double sum = 0;
        for (std::size_t i = 0; i < tokens.size(); ++i) {
            std::size_t length = context_length(i);
            sum -= std::log(probability(tokens.data() + i - length, length, tokens[i]));
        }
        return std::exp(sum / static_cast<double>(tokens.size()));
    }

    std::size_t order() const { return order_; }

private:
    struct Row {
        std::uint32_t total = 0;
        std::unordered_map<ssg::TokenId, std::uint32_t> next;
    };

    std::size_t context_length(std::size_t position) const { return std::min(position, order_); }

    // The context as a string of raw bytes, so it can be a hash map key.
    static std::string context_key(const ssg::TokenId* context, std::size_t length) {
        return std::string(reinterpret_cast<const char*>(context), length * sizeof(ssg::TokenId));
    }

    std::size_t order_;
    std::size_t vocab_size_;
    std::size_t num_edges_ = 0;
    std::unordered_map<std::string, Row> rows_;
};

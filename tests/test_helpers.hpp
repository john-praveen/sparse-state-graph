// Helpers shared by the test files.
#pragma once

#include <cstdio>
#include <filesystem>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "ssg/graph.hpp"
#include "ssg/model.hpp"

namespace testing_util {

// A path in the temp folder that is deleted when the object goes away (RAII).
class TempFile {
public:
    explicit TempFile(const std::string& name)
        : path_((std::filesystem::temp_directory_path() / ("ssg_test_" + name)).string()) {
        std::remove(path_.c_str());
    }
    ~TempFile() { std::remove(path_.c_str()); }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;

    const std::string& path() const { return path_; }

private:
    std::string path_;
};

// A reproducible pseudo-random token stream. Not uniform: low ids are more common,
// so we get some states with many edges and some with few, like real text.
inline std::vector<ssg::TokenId> random_stream(std::size_t length, ssg::TokenId alphabet, unsigned seed) {
    std::mt19937 rng(seed);
    std::vector<ssg::TokenId> tokens;
    for (std::size_t i = 0; i < length; ++i) {
        ssg::TokenId a = rng() % alphabet;
        ssg::TokenId b = rng() % alphabet;
        tokens.push_back(std::min(a, b));
    }
    return tokens;
}

// True if both graphs hold exactly the same states, edges and counts.
inline ::testing::AssertionResult graphs_equal(const ssg::Graph& a, const ssg::Graph& b) {
    if (a.max_order() != b.max_order()) return ::testing::AssertionFailure() << "max_order differs";
    if (a.num_states() != b.num_states()) {
        return ::testing::AssertionFailure() << "num_states " << a.num_states() << " vs " << b.num_states();
    }
    if (a.num_edges() != b.num_edges()) {
        return ::testing::AssertionFailure() << "num_edges " << a.num_edges() << " vs " << b.num_edges();
    }
    for (const auto& entry : a.states()) {
        auto other = b.states().find(entry.first);
        if (other == b.states().end()) return ::testing::AssertionFailure() << "a state is missing";
        const auto& x = entry.second;
        const auto& y = other->second;
        if (x.total != y.total || x.edges.size() != y.edges.size()) {
            return ::testing::AssertionFailure() << "a state differs in total or size";
        }
        for (std::size_t i = 0; i < x.edges.size(); ++i) {
            if (x.edges[i].token != y.edges[i].token || x.edges[i].count != y.edges[i].count) {
                return ::testing::AssertionFailure() << "an edge differs";
            }
        }
    }
    return ::testing::AssertionSuccess();
}

inline ssg::Graph trained_graph(const std::vector<ssg::TokenId>& tokens, std::size_t order, ssg::TokenId vocab) {
    ssg::Model<ssg::Graph> model(ssg::Graph(order), vocab);
    model.learn_all(tokens);
    return std::move(model.graph());
}

}  // namespace testing_util

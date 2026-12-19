#include <gtest/gtest.h>

#include "ssg/compact_graph.hpp"
#include "test_helpers.hpp"

using namespace ssg;
using testing_util::graphs_equal;
using testing_util::random_stream;
using testing_util::trained_graph;

TEST(CompactGraph, EmptyGraphFindsNothing) {
    CompactGraph compact(3);
    StateInfo info;
    EXPECT_FALSE(compact.lookup(123, 1, info));
    EXPECT_EQ(compact.edges(123).size(), 0u);
    EXPECT_EQ(compact.num_states(), 0u);
}

TEST(CompactGraph, ContainsTheSameDataAsTheGraphItWasBuiltFrom) {
    Graph graph = trained_graph(random_stream(5000, 20, 1), 4, 20);
    CompactGraph compact = CompactGraph::from_graph(graph);

    EXPECT_EQ(compact.num_states(), graph.num_states());
    EXPECT_EQ(compact.num_edges(), graph.num_edges());
    for (const auto& entry : graph.states()) {
        for (const Edge& edge : entry.second.edges) {
            StateInfo a, b;
            ASSERT_TRUE(graph.lookup(entry.first, edge.token, a));
            ASSERT_TRUE(compact.lookup(entry.first, edge.token, b));
            EXPECT_EQ(a.count, b.count);
            EXPECT_EQ(a.total, b.total);
            EXPECT_EQ(a.distinct, b.distinct);
        }
    }
}

TEST(CompactGraph, ConvertingBackGivesTheOriginalGraph) {
    Graph graph = trained_graph(random_stream(3000, 15, 2), 3, 15);
    EXPECT_TRUE(graphs_equal(graph, CompactGraph::from_graph(graph).to_graph()));
}

TEST(CompactGraph, UnknownKeysAreNotFound) {
    Graph graph = trained_graph(random_stream(1000, 10, 3), 3, 10);
    CompactGraph compact = CompactGraph::from_graph(graph);
    StateInfo info;
    int misses = 0;
    for (StateKey key = 1; key < 2000; ++key) {  // tiny numbers are (almost surely) not real keys
        if (graph.states().count(key) == 0) {
            EXPECT_FALSE(compact.lookup(key, 1, info));
            ++misses;
        }
    }
    EXPECT_GT(misses, 1900);
}

TEST(CompactGraph, BuildAddsTheCountsOfTheTwoInputs) {
    Graph first(2), second(2);
    first.add(1, 10, 2);
    first.add(2, 10, 1);
    second.add(1, 10, 3);
    second.add(1, 11, 1);
    second.add(3, 10, 4);

    CompactGraph base = CompactGraph::from_graph(first);
    CompactGraph merged = CompactGraph::build(base, second);

    first.merge(second);
    EXPECT_TRUE(graphs_equal(first, merged.to_graph()));
}

TEST(CompactGraph, BuildRejectsDifferentOrders) {
    CompactGraph base(2);
    Graph extra(3);
    EXPECT_THROW(CompactGraph::build(base, extra), std::invalid_argument);
}

TEST(CompactGraph, BucketIndexAndPlainBinarySearchGiveTheSameAnswers) {
    Graph graph = trained_graph(random_stream(20000, 30, 4), 5, 30);
    CompactGraph with_index = CompactGraph::from_graph(graph);
    CompactGraph without_index = CompactGraph::from_graph(graph);
    without_index.set_use_bucket_index(false);

    for (const auto& entry : graph.states()) {
        StateInfo a, b;
        ASSERT_TRUE(with_index.lookup(entry.first, entry.second.edges[0].token, a));
        ASSERT_TRUE(without_index.lookup(entry.first, entry.second.edges[0].token, b));
        EXPECT_EQ(a.count, b.count);
        EXPECT_EQ(a.total, b.total);
    }
    // and for keys that are not there
    StateInfo info;
    for (StateKey key = 0; key < 500; ++key) {
        EXPECT_EQ(with_index.lookup(key * 7919, 1, info), without_index.lookup(key * 7919, 1, info));
    }
}

TEST(CompactGraph, IsSmallerThanTheHashMapGraph) {
    Graph graph = trained_graph(random_stream(20000, 30, 5), 5, 30);
    CompactGraph compact = CompactGraph::from_graph(graph);
    EXPECT_LT(compact.memory_bytes(), graph.memory_bytes());
}

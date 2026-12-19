#include <gtest/gtest.h>

#include "ssg/graph.hpp"
#include "test_helpers.hpp"

using namespace ssg;

TEST(MakeKey, SameContextSameKeyDifferentContextDifferentKey) {
    TokenId a[] = {1, 2, 3};
    TokenId b[] = {1, 2, 3};
    TokenId c[] = {3, 2, 1};
    TokenId d[] = {1, 2};
    EXPECT_EQ(make_key(a, 3), make_key(b, 3));
    EXPECT_NE(make_key(a, 3), make_key(c, 3));  // order matters
    EXPECT_NE(make_key(a, 3), make_key(d, 2));  // length matters
    EXPECT_NE(make_key(a, 0), make_key(a, 1));
}

TEST(Graph, StartsEmpty) {
    Graph graph(3);
    EXPECT_EQ(graph.max_order(), 3u);
    EXPECT_EQ(graph.num_states(), 0u);
    EXPECT_EQ(graph.num_edges(), 0u);
    StateInfo info;
    EXPECT_FALSE(graph.lookup(42, 1, info));
}

TEST(Graph, AddCountsEdges) {
    Graph graph(2);
    graph.add(10, 5);
    graph.add(10, 5);
    graph.add(10, 7);

    StateInfo info;
    ASSERT_TRUE(graph.lookup(10, 5, info));
    EXPECT_EQ(info.count, 2u);
    EXPECT_EQ(info.total, 3u);
    EXPECT_EQ(info.distinct, 2u);

    ASSERT_TRUE(graph.lookup(10, 99, info));  // the state exists, this token was never seen
    EXPECT_EQ(info.count, 0u);
    EXPECT_EQ(graph.num_states(), 1u);
    EXPECT_EQ(graph.num_edges(), 2u);
}

TEST(Graph, EdgesStaySortedByToken) {
    Graph graph(1);
    for (TokenId t : {9u, 3u, 7u, 1u, 5u}) graph.add(1, t);
    EdgeRange range = graph.edges(1);
    ASSERT_EQ(range.size(), 5u);
    for (const Edge* e = range.begin + 1; e != range.end; ++e) EXPECT_LT((e - 1)->token, e->token);
}

TEST(Graph, AddingZeroDoesNothing) {
    Graph graph(1);
    graph.add(1, 2, 0);
    EXPECT_EQ(graph.num_states(), 0u);
}

TEST(Graph, CountsDoNotWrapAround) {
    Graph graph(1);
    graph.add(1, 2, UINT32_MAX);
    graph.add(1, 2, 10);
    StateInfo info;
    ASSERT_TRUE(graph.lookup(1, 2, info));
    EXPECT_EQ(info.count, UINT32_MAX);
    EXPECT_EQ(info.total, UINT32_MAX);
}

TEST(Graph, ForEachEdgeVisitsEveryEdge) {
    Graph graph(1);
    graph.add(1, 4, 2);
    graph.add(1, 6, 3);
    std::uint32_t sum = 0;
    int visited = 0;
    graph.for_each_edge(1, [&](TokenId, std::uint32_t count) { sum += count; ++visited; });
    EXPECT_EQ(visited, 2);
    EXPECT_EQ(sum, 5u);
    graph.for_each_edge(777, [&](TokenId, std::uint32_t) { FAIL() << "unknown state has no edges"; });
}

TEST(Graph, MergeAddsCounts) {
    Graph a(2), b(2);
    a.add(1, 10, 2);
    a.add(2, 10, 1);
    b.add(1, 10, 3);  // same edge as in a
    b.add(1, 11, 1);  // new edge in an existing state
    b.add(3, 10, 4);  // new state
    a.merge(b);

    StateInfo info;
    ASSERT_TRUE(a.lookup(1, 10, info));
    EXPECT_EQ(info.count, 5u);
    EXPECT_EQ(info.total, 6u);
    EXPECT_EQ(info.distinct, 2u);
    ASSERT_TRUE(a.lookup(3, 10, info));
    EXPECT_EQ(info.count, 4u);
    EXPECT_EQ(a.num_states(), 3u);
    EXPECT_EQ(a.num_edges(), 4u);
}

TEST(Graph, MergeRejectsDifferentOrders) {
    Graph a(2), b(3);
    EXPECT_THROW(a.merge(b), std::invalid_argument);
}

TEST(Graph, MemoryEstimateGrowsWithData) {
    Graph graph(2);
    std::size_t empty = graph.memory_bytes();
    for (TokenId t = 0; t < 100; ++t) graph.add(t, t);
    EXPECT_GT(graph.memory_bytes(), empty);
}

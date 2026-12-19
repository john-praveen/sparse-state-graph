#include <gtest/gtest.h>

#include "ssg/hybrid_graph.hpp"
#include "test_helpers.hpp"

using namespace ssg;
using testing_util::random_stream;

TEST(HybridGraph, CompactsWhenTheDeltaGetsBigEnough) {
    HybridGraph graph(2, /*min_delta_edges=*/10);
    EXPECT_EQ(graph.num_compactions(), 0u);
    for (TokenId t = 0; t < 10; ++t) graph.add(t, t);
    EXPECT_EQ(graph.num_compactions(), 1u);
    EXPECT_EQ(graph.delta().num_edges(), 0u);
    EXPECT_EQ(graph.base().num_edges(), 10u);
}

TEST(HybridGraph, SeesDataFromBothPartsAndAddsThemUp) {
    HybridGraph graph(1, 1000);
    graph.add(5, 1, 2);
    graph.add(5, 2, 1);
    graph.compact();      // both edges move to the base
    graph.add(5, 2, 4);   // token 2 now also exists in the delta
    graph.add(5, 3, 1);   // token 3 only in the delta

    StateInfo info;
    ASSERT_TRUE(graph.lookup(5, 2, info));
    EXPECT_EQ(info.count, 5u);
    EXPECT_EQ(info.total, 8u);
    EXPECT_EQ(info.distinct, 3u);  // tokens 1, 2, 3: token 2 is counted once
}

TEST(HybridGraph, ManualCompactOfAnEmptyDeltaDoesNothing) {
    HybridGraph graph(2);
    graph.compact();
    EXPECT_EQ(graph.num_compactions(), 0u);
}

// The important test: learning through a hybrid graph, with compactions happening
// all the time, must give exactly the same predictions as the plain hash-map graph.
TEST(HybridGraph, GivesTheSameAnswersAsThePlainGraph) {
    const TokenId vocab = 12;
    std::vector<TokenId> stream = random_stream(6000, vocab, 21);

    Model<Graph> plain(Graph(4), vocab);
    Model<HybridGraph> hybrid(HybridGraph(4, /*min_delta_edges=*/50), vocab);
    plain.learn_all(stream);
    hybrid.learn_all(stream);
    EXPECT_GT(hybrid.graph().num_compactions(), 3u);

    std::vector<TokenId> queries = random_stream(600, vocab, 22);
    for (std::size_t i = 4; i < queries.size(); ++i) {
        std::vector<TokenId> context(queries.begin() + static_cast<std::ptrdiff_t>(i - 4),
                                     queries.begin() + static_cast<std::ptrdiff_t>(i));
        for (TokenId t = 0; t < vocab; ++t) {
            ASSERT_NEAR(plain.probability(context, t), hybrid.probability(context, t), 1e-12);
        }
        std::vector<Prediction> a = plain.top_k(context, 3);
        std::vector<Prediction> b = hybrid.top_k(context, 3);
        ASSERT_EQ(a.size(), b.size());
        for (std::size_t k = 0; k < a.size(); ++k) EXPECT_EQ(a[k].token, b[k].token);
    }
    EXPECT_NEAR(plain.perplexity(queries), hybrid.perplexity(queries), 1e-9);
}

TEST(HybridGraph, AfterCompactingEverythingMatchesTheGraph) {
    std::vector<TokenId> stream = random_stream(3000, 8, 31);
    Model<Graph> plain(Graph(3), 8);
    Model<HybridGraph> hybrid(HybridGraph(3, 100), 8);
    plain.learn_all(stream);
    hybrid.learn_all(stream);
    hybrid.graph().compact();
    EXPECT_TRUE(testing_util::graphs_equal(plain.graph(), hybrid.graph().base().to_graph()));
}

#include <gtest/gtest.h>

#include <cmath>

#include "ssg/model.hpp"
#include "test_helpers.hpp"

using namespace ssg;
using testing_util::random_stream;

namespace {

// Tokens 1 and 2 alternate: 1 2 1 2 1 2 ...  (id 0 is left free, like <unk>)
std::vector<TokenId> alternating(std::size_t length) {
    std::vector<TokenId> tokens;
    for (std::size_t i = 0; i < length; ++i) tokens.push_back(i % 2 == 0 ? 1 : 2);
    return tokens;
}

}  // namespace

TEST(Model, RejectsAnEmptyVocabulary) {
    EXPECT_THROW(Model<Graph>(Graph(2), 0), std::invalid_argument);
}

TEST(Model, LearningCreatesStatesForEveryContextLength) {
    Model<Graph> model(Graph(2), 5);
    model.learn_all({1, 2, 3});
    // Token 1: only the empty context.                  -> 1 edge
    // Token 2: contexts [], [1].                        -> 2 edges
    // Token 3: contexts [], [2], [1 2].                 -> 3 edges
    EXPECT_EQ(model.graph().num_edges(), 6u);
    // The states are [], [1], [2] and [1 2]. The empty one has 3 edges, the others one each.
    EXPECT_EQ(model.graph().num_states(), 4u);
}

TEST(Model, ResetHistoryStopsContextsFromCrossingDocuments) {
    Model<Graph> model(Graph(2), 5);
    model.learn_all({1, 2});
    model.reset_history();
    model.learn_all({3, 4});
    // Nothing ever followed token 2 (the model forgot it before seeing token 3),
    // so there must be no state for the context [2] at all.
    TokenId two = 2;
    StateInfo info;
    EXPECT_FALSE(model.graph().lookup(make_key(&two, 1), 3, info));
    EXPECT_TRUE(model.top_k({2}, 5).size() > 0);  // it still answers, by backing off to order 0
}

TEST(Model, PredictsTheTokenThatFollowedBefore) {
    Model<Graph> model(Graph(3), 3);
    model.learn_all(alternating(40));
    std::vector<Prediction> after_one = model.top_k({1}, 1);
    ASSERT_EQ(after_one.size(), 1u);
    EXPECT_EQ(after_one[0].token, 2u);
    EXPECT_GT(after_one[0].prob, 0.9);

    std::vector<Prediction> after_two = model.top_k({1, 2}, 1);
    EXPECT_EQ(after_two[0].token, 1u);
}

TEST(Model, LongerContextBeatsShorterContext) {
    // After "1" comes 2 or 3 equally often, but after "9 1" it is always 3.
    Model<Graph> model(Graph(2), 10);
    for (int i = 0; i < 20; ++i) {
        model.reset_history();
        model.learn_all({1, 2});
        model.reset_history();
        model.learn_all({9, 1, 3});
    }
    EXPECT_GT(model.probability({9, 1}, 3), model.probability({1}, 3));
    EXPECT_EQ(model.top_k({9, 1}, 1)[0].token, 3u);
}

TEST(Model, DiscountedProbabilitiesSumToOne) {
    const TokenId vocab = 12;
    Model<Graph> model(Graph(3), vocab);
    model.learn_all(random_stream(5000, vocab, 1));

    std::vector<std::vector<TokenId>> contexts = {{}, {0}, {1, 0}, {3, 2, 0}, {11, 11, 11}, {7, 7, 7, 7, 7}};
    for (const auto& context : contexts) {
        double sum = 0;
        for (TokenId t = 0; t < vocab; ++t) sum += model.probability(context, t);
        EXPECT_NEAR(sum, 1.0, 1e-9) << "context size " << context.size();
    }
}

TEST(Model, UntrainedModelIsUniform) {
    Model<Graph> model(Graph(3), 8);
    EXPECT_DOUBLE_EQ(model.probability({1, 2}, 5), 1.0 / 8);
    EXPECT_TRUE(model.top_k({1, 2}, 3).empty());
}

TEST(Model, UnseenContextBacksOffToShorterOnes) {
    Model<Graph> model(Graph(3), 6);
    model.learn_all(alternating(30));
    // Context {5,5,1} was never seen, but its last token (1) was, and 2 follows 1.
    EXPECT_EQ(model.top_k({5, 5, 1}, 1)[0].token, 2u);
    EXPECT_GT(model.probability({5, 5, 1}, 2), model.probability({5, 5, 1}, 4));
    // A token that was never seen still gets a small, non-zero probability.
    EXPECT_GT(model.probability({5, 5, 1}, 4), 0.0);
}

TEST(Model, OnlyTheLastTokensOfALongContextAreUsed) {
    Model<Graph> model(Graph(2), 6);
    model.learn_all(random_stream(500, 6, 2));
    EXPECT_DOUBLE_EQ(model.probability({4, 4, 4, 1, 2}, 3), model.probability({1, 2}, 3));
}

TEST(Model, StupidBackoffUsesTheLongestContextThatKnowsTheToken) {
    Model<Graph> model(Graph(2), 6, Smoothing::StupidBackoff);
    model.learn_all(alternating(30));
    // Seen with the full context: score is the plain relative frequency.
    EXPECT_NEAR(model.probability({1}, 2), 1.0, 1e-12);

    // Never seen after 2 -> backs off once to the empty context and pays the 0.4 penalty.
    // The empty context has token 1 about half of the time.
    double plain = model.probability({}, 1);
    EXPECT_NEAR(model.probability({1}, 1), 0.4 * plain, 1e-12);
}

TEST(Model, TopKIsSortedAndNotLongerThanK) {
    Model<Graph> model(Graph(2), 10);
    model.learn_all(random_stream(3000, 10, 3));
    std::vector<Prediction> top = model.top_k({1}, 4);
    ASSERT_EQ(top.size(), 4u);
    for (std::size_t i = 1; i < top.size(); ++i) EXPECT_GE(top[i - 1].prob, top[i].prob);
    EXPECT_NEAR(top[0].prob, model.probability({1}, top[0].token), 1e-12);
}

TEST(Model, SampleFollowsTheLearnedPattern) {
    Model<Graph> model(Graph(2), 5);
    model.learn_all(alternating(100));
    std::mt19937 rng(7);
    for (int i = 0; i < 50; ++i) EXPECT_EQ(model.sample({1}, rng), 2u);
}

TEST(Model, SampleFromUntrainedModelStaysInsideTheVocabulary) {
    Model<Graph> model(Graph(2), 5);
    std::mt19937 rng(7);
    for (int i = 0; i < 50; ++i) EXPECT_LT(model.sample({1}, rng), 5u);
}

TEST(Model, PerplexityOfUntrainedModelEqualsVocabularySize) {
    Model<Graph> model(Graph(3), 7);
    EXPECT_NEAR(model.perplexity({1, 2, 3, 4, 5}), 7.0, 1e-9);
}

TEST(Model, PerplexityIsLowForPredictableTextAndHighForSurprisingText) {
    Model<Graph> model(Graph(3), 3);
    model.learn_all(alternating(200));
    EXPECT_LT(model.perplexity(alternating(50)), 1.2);

    std::vector<TokenId> surprising = {1, 1, 1, 1, 2, 2, 2, 2, 1, 1, 2, 2};
    EXPECT_GT(model.perplexity(surprising), 2.0);
}

TEST(Model, PerplexityOfEmptyInputIsAnError) {
    Model<Graph> model(Graph(2), 3);
    EXPECT_THROW(model.perplexity({}), std::invalid_argument);
}

TEST(Model, PerplexityDoesNotChangeTheModel) {
    Model<Graph> model(Graph(2), 4);
    model.learn_all(random_stream(300, 4, 4));
    std::size_t edges = model.graph().num_edges();
    double first = model.perplexity(random_stream(100, 4, 5));
    double second = model.perplexity(random_stream(100, 4, 5));
    EXPECT_DOUBLE_EQ(first, second);
    EXPECT_EQ(model.graph().num_edges(), edges);
}

TEST(Model, OnlinePerplexityImprovesAsTheModelLearns) {
    Model<Graph> model(Graph(3), 3);
    double online = model.online_perplexity(alternating(300));
    EXPECT_LT(online, 3.0);  // an untrained model would be stuck at exactly 3
    EXPECT_LT(model.perplexity(alternating(50)), online);  // and it kept learning
}

TEST(Model, VocabularyCanGrowWhileLearning) {
    Model<Graph> model(Graph(2), 3);
    model.learn_all({1, 2, 1, 2});
    model.set_vocab_size(10);
    model.learn_all({7, 8, 7, 8});
    EXPECT_EQ(model.top_k({7}, 1)[0].token, 8u);
}

TEST(Model, MergedGraphsEqualOneGraphTrainedOnBothParts) {
    std::vector<TokenId> part_a = random_stream(2000, 9, 10);
    std::vector<TokenId> part_b = random_stream(1500, 9, 11);

    Graph a = testing_util::trained_graph(part_a, 4, 9);
    a.merge(testing_util::trained_graph(part_b, 4, 9));

    // One model that reads A, forgets its history, then reads B: contexts never cross the seam.
    Model<Graph> both(Graph(4), 9);
    both.learn_all(part_a);
    both.reset_history();
    both.learn_all(part_b);

    EXPECT_TRUE(testing_util::graphs_equal(a, both.graph()));
}

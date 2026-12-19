#include <gtest/gtest.h>

#include <fstream>

#include "ssg/compact_graph.hpp"
#include "test_helpers.hpp"

using namespace ssg;
using testing_util::TempFile;

namespace {

std::string read_all(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

void write_all(const std::string& path, const std::string& bytes) {
    std::ofstream out(path, std::ios::binary);
    out.write(bytes.data(), static_cast<std::streamsize>(bytes.size()));
}

}  // namespace

TEST(Persistence, GraphSurvivesASaveAndLoad) {
    TempFile file("graph_roundtrip.graph");
    Graph original = testing_util::trained_graph(testing_util::random_stream(8000, 25, 1), 5, 25);
    original.save(file.path());

    Graph loaded = Graph::load(file.path());
    EXPECT_TRUE(testing_util::graphs_equal(original, loaded));
}

TEST(Persistence, EmptyGraphSurvivesASaveAndLoad) {
    TempFile file("graph_empty.graph");
    Graph(4).save(file.path());
    Graph loaded = Graph::load(file.path());
    EXPECT_EQ(loaded.max_order(), 4u);
    EXPECT_EQ(loaded.num_states(), 0u);
}

TEST(Persistence, LoadedModelPredictsLikeTheOriginal) {
    TempFile file("graph_predict.graph");
    std::vector<TokenId> stream = testing_util::random_stream(4000, 10, 2);
    Model<Graph> original(Graph(3), 10);
    original.learn_all(stream);
    original.graph().save(file.path());

    Model<Graph> loaded(Graph::load(file.path()), 10);
    std::vector<TokenId> test = testing_util::random_stream(300, 10, 3);
    EXPECT_DOUBLE_EQ(original.perplexity(test), loaded.perplexity(test));
}

TEST(Persistence, CompactGraphCanBeSavedAndLoadedDirectly) {
    TempFile file("compact_roundtrip.graph");
    Graph graph = testing_util::trained_graph(testing_util::random_stream(2000, 9, 4), 3, 9);
    CompactGraph::from_graph(graph).save(file.path());
    EXPECT_TRUE(testing_util::graphs_equal(graph, CompactGraph::load(file.path()).to_graph()));
}

TEST(Persistence, MissingFileThrows) {
    TempFile file("graph_missing.graph");
    EXPECT_THROW(Graph::load(file.path()), std::runtime_error);
}

TEST(Persistence, WrongMagicThrows) {
    TempFile file("graph_magic.graph");
    Graph graph = testing_util::trained_graph({1, 2, 3, 1, 2, 3}, 2, 4);
    graph.save(file.path());
    std::string bytes = read_all(file.path());
    bytes[0] = 'X';
    write_all(file.path(), bytes);
    EXPECT_THROW(Graph::load(file.path()), std::runtime_error);
}

TEST(Persistence, TruncatedFileThrows) {
    TempFile file("graph_truncated.graph");
    Graph graph = testing_util::trained_graph(testing_util::random_stream(500, 6, 5), 3, 6);
    graph.save(file.path());
    std::string bytes = read_all(file.path());
    for (std::size_t keep : {std::size_t(0), std::size_t(10), std::size_t(31), bytes.size() / 2, bytes.size() - 1}) {
        write_all(file.path(), bytes.substr(0, keep));
        EXPECT_THROW(Graph::load(file.path()), std::runtime_error) << "kept " << keep << " bytes";
    }
}

TEST(Persistence, CorruptedContentIsDetectedInsteadOfCrashing) {
    TempFile file("graph_corrupt.graph");
    Graph graph = testing_util::trained_graph(testing_util::random_stream(500, 6, 6), 3, 6);
    graph.save(file.path());
    std::string good = read_all(file.path());

    // Byte 32 is the first byte of the first key, the last bytes are the last edge's count.
    // Flipping bytes in the key/offset/edge areas must produce an error or a valid graph, never UB.
    for (std::size_t position = 32; position < good.size(); position += 13) {
        std::string bad = good;
        bad[position] = static_cast<char>(bad[position] ^ 0xFF);
        write_all(file.path(), bad);
        try {
            Graph loaded = Graph::load(file.path());
            StateInfo info;
            loaded.lookup(1, 1, info);  // the loaded graph must be safe to use
        } catch (const std::runtime_error&) {
            // detected: fine
        }
    }
}

TEST(Persistence, HugeCountsInTheHeaderAreRejectedBeforeAllocating) {
    TempFile file("graph_huge.graph");
    Graph graph = testing_util::trained_graph({1, 2, 3}, 2, 4);
    graph.save(file.path());
    std::string bytes = read_all(file.path());
    // num_states lives at byte offset 16 (8 magic + 4 version + 4 order)
    for (int i = 0; i < 8; ++i) bytes[16 + i] = static_cast<char>(0x7F);
    write_all(file.path(), bytes);
    EXPECT_THROW(Graph::load(file.path()), std::runtime_error);
}

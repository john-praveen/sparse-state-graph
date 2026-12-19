#include <gtest/gtest.h>

#include <fstream>

#include "ssg/tokenizer.hpp"
#include "test_helpers.hpp"

using namespace ssg;

TEST(CharTokenizer, StartsWithOnlyTheUnknownToken) {
    CharTokenizer tokenizer;
    EXPECT_EQ(tokenizer.vocab_size(), 1u);
    EXPECT_EQ(tokenizer.token_text(Tokenizer::kUnknown), "<unk>");
}

TEST(CharTokenizer, IdsAreCompactAndRepeatedCharactersShareAnId) {
    CharTokenizer tokenizer;
    tokenizer.fit("hello");  // h e l l o -> 4 different characters
    EXPECT_EQ(tokenizer.vocab_size(), 1u + 4u);

    std::vector<TokenId> ids = tokenizer.encode("hello");
    ASSERT_EQ(ids.size(), 5u);
    EXPECT_EQ(ids[2], ids[3]);  // the two l's
    for (TokenId id : ids) EXPECT_LT(id, tokenizer.vocab_size());
}

TEST(CharTokenizer, EncodeThenDecodeGivesTheSameText) {
    CharTokenizer tokenizer;
    std::string text = "To be, or not to be\nthat is the question.";
    tokenizer.fit(text);
    EXPECT_EQ(tokenizer.decode(tokenizer.encode(text)), text);
}

TEST(CharTokenizer, UnseenCharacterBecomesUnknown) {
    CharTokenizer tokenizer;
    tokenizer.fit("abc");
    std::vector<TokenId> ids = tokenizer.encode("abz");
    EXPECT_NE(ids[1], Tokenizer::kUnknown);
    EXPECT_EQ(ids[2], Tokenizer::kUnknown);
}

TEST(CharTokenizer, FittingAgainKeepsOldIdsAndAddsNewOnes) {
    CharTokenizer tokenizer;
    tokenizer.fit("ab");
    TokenId a = tokenizer.encode("a")[0];
    tokenizer.fit("abc");
    EXPECT_EQ(tokenizer.encode("a")[0], a);
    EXPECT_EQ(tokenizer.vocab_size(), 4u);
}

TEST(CharTokenizer, EmptyTextGivesNoTokens) {
    CharTokenizer tokenizer;
    EXPECT_TRUE(tokenizer.encode("").empty());
    EXPECT_EQ(tokenizer.decode({}), "");
}

TEST(WordTokenizer, SplitsWordsAndPunctuation) {
    WordTokenizer tokenizer;
    std::string text = "Hello, world!\nIt's fine.";
    tokenizer.fit(text);
    // Hello , world ! \n It's fine .   -> 8 tokens, all different
    EXPECT_EQ(tokenizer.vocab_size(), 1u + 8u);
    EXPECT_EQ(tokenizer.encode(text).size(), 8u);
}

TEST(WordTokenizer, DecodePutsSpacesBackInTheRightPlaces) {
    WordTokenizer tokenizer;
    std::string text = "Hello, world!\nIt's fine.";
    tokenizer.fit(text);
    EXPECT_EQ(tokenizer.decode(tokenizer.encode(text)), text);
}

TEST(WordTokenizer, ExtraSpacesAreIgnored) {
    WordTokenizer tokenizer;
    tokenizer.fit("a   b\t c");
    EXPECT_EQ(tokenizer.encode("a   b\t c").size(), 3u);
}

TEST(WordTokenizer, UnseenWordBecomesUnknown) {
    WordTokenizer tokenizer;
    tokenizer.fit("the cat sat");
    std::vector<TokenId> ids = tokenizer.encode("the dog sat");
    EXPECT_EQ(ids[1], Tokenizer::kUnknown);
    EXPECT_NE(ids[0], Tokenizer::kUnknown);
}

TEST(Tokenizer, FactoryMakesBothKindsAndRejectsOthers) {
    EXPECT_EQ(make_tokenizer("char")->kind(), "char");
    EXPECT_EQ(make_tokenizer("word")->kind(), "word");
    EXPECT_THROW(make_tokenizer("subword"), std::invalid_argument);
}

TEST(Tokenizer, TokenTextRejectsIdsOutsideTheVocabulary) {
    CharTokenizer tokenizer;
    EXPECT_THROW(tokenizer.token_text(5), std::out_of_range);
}

TEST(Tokenizer, SaveAndLoadKeepTheVocabulary) {
    testing_util::TempFile file("vocab_roundtrip.vocab");
    WordTokenizer original;
    original.fit("the cat sat on the mat.\nThe end.");
    original.save(file.path());

    std::unique_ptr<Tokenizer> loaded = Tokenizer::load(file.path());
    EXPECT_EQ(loaded->kind(), "word");
    EXPECT_EQ(loaded->vocab_size(), original.vocab_size());
    std::string text = "the cat sat.\nThe mat";
    EXPECT_EQ(loaded->encode(text), original.encode(text));
}

TEST(Tokenizer, LoadingAnythingElseThrows) {
    testing_util::TempFile missing("vocab_missing.vocab");
    EXPECT_THROW(Tokenizer::load(missing.path()), std::runtime_error);

    testing_util::TempFile garbage("vocab_garbage.vocab");
    {
        std::ofstream out(garbage.path(), std::ios::binary);
        out << "this is not a vocabulary file";
    }
    EXPECT_THROW(Tokenizer::load(garbage.path()), std::runtime_error);
}

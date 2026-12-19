#include <gtest/gtest.h>

#include <fstream>

#include "ssg/util.hpp"
#include "test_helpers.hpp"

using namespace ssg;

TEST(Util, ReadTextFileReturnsTheContent) {
    testing_util::TempFile file("util_read.txt");
    {
        std::ofstream out(file.path(), std::ios::binary);
        out << "line one\nline two\n";
    }
    EXPECT_EQ(read_text_file(file.path()), "line one\nline two\n");
}

TEST(Util, ReadTextFileThrowsForMissingFile) {
    testing_util::TempFile file("util_missing.txt");
    EXPECT_THROW(read_text_file(file.path()), std::runtime_error);
}

TEST(Util, SplitKeepsOrderAndSizes) {
    std::vector<TokenId> tokens;
    for (TokenId i = 0; i < 100; ++i) tokens.push_back(i);
    Split split = split_train_test(tokens, 0.1);
    EXPECT_EQ(split.train.size(), 90u);
    EXPECT_EQ(split.test.size(), 10u);
    EXPECT_EQ(split.train.back(), 89u);
    EXPECT_EQ(split.test.front(), 90u);
}

TEST(Util, SplitWithZeroFractionKeepsEverythingForTraining) {
    Split split = split_train_test({1, 2, 3}, 0.0);
    EXPECT_EQ(split.train.size(), 3u);
    EXPECT_TRUE(split.test.empty());
}

TEST(Util, SplitRejectsBadFractions) {
    EXPECT_THROW(split_train_test({1, 2, 3}, 1.0), std::invalid_argument);
    EXPECT_THROW(split_train_test({1, 2, 3}, -0.1), std::invalid_argument);
}

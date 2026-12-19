// Small helpers used by the command line tool, the tests and the benchmarks.
#pragma once

#include <string>
#include <vector>

#include "ssg/types.hpp"

namespace ssg {

// Reads a whole file into a string. Throws std::runtime_error if it cannot be read.
std::string read_text_file(const std::string& path);

// The tokens split into the first part (train) and the rest (test).
// `test_fraction` is between 0 and 1, e.g. 0.1 keeps the last 10% for testing.
struct Split {
    std::vector<TokenId> train;
    std::vector<TokenId> test;
};
Split split_train_test(const std::vector<TokenId>& tokens, double test_fraction);

}  // namespace ssg

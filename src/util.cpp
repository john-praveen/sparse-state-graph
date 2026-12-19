#include "ssg/util.hpp"

#include <fstream>
#include <sstream>
#include <stdexcept>

namespace ssg {

std::string read_text_file(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open file: " + path);
    std::ostringstream buffer;
    buffer << in.rdbuf();
    return buffer.str();
}

Split split_train_test(const std::vector<TokenId>& tokens, double test_fraction) {
    if (test_fraction < 0.0 || test_fraction >= 1.0) {
        throw std::invalid_argument("test_fraction must be in [0, 1)");
    }
    std::size_t test_size = static_cast<std::size_t>(tokens.size() * test_fraction);
    std::size_t train_size = tokens.size() - test_size;
    Split split;
    split.train.assign(tokens.begin(), tokens.begin() + static_cast<std::ptrdiff_t>(train_size));
    split.test.assign(tokens.begin() + static_cast<std::ptrdiff_t>(train_size), tokens.end());
    return split;
}

}  // namespace ssg

// Tokenizers turn text into compact integer ids and back.
#pragma once

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "ssg/types.hpp"

namespace ssg {

// Base class. It owns the vocabulary (token text <-> id). The two subclasses only
// decide how a text is cut into pieces and how pieces are glued back together.
//
// Id 0 is always the "unknown" token. Text we have not seen during fit() becomes id 0.
class Tokenizer {
public:
    static constexpr TokenId kUnknown = 0;

    virtual ~Tokenizer() = default;

    // Adds every token found in `text` to the vocabulary. Can be called many times,
    // so the vocabulary can keep growing while the model learns online.
    void fit(const std::string& text);

    std::vector<TokenId> encode(const std::string& text) const;
    std::string decode(const std::vector<TokenId>& ids) const;

    std::size_t vocab_size() const { return id_to_text_.size(); }
    const std::string& token_text(TokenId id) const;

    // "char" or "word".
    virtual std::string kind() const = 0;

    void save(const std::string& path) const;
    static std::unique_ptr<Tokenizer> load(const std::string& path);

protected:
    Tokenizer();  // only subclasses can be created

    virtual std::vector<std::string> split(const std::string& text) const = 0;
    virtual std::string join(const std::vector<std::string>& pieces) const = 0;

private:
    TokenId add_token(const std::string& piece);

    std::vector<std::string> id_to_text_;
    std::unordered_map<std::string, TokenId> text_to_id_;
};

// One token per byte. Works for any text, but a non-ASCII character
// (several bytes in UTF-8) becomes several tokens.
class CharTokenizer : public Tokenizer {
public:
    std::string kind() const override { return "char"; }

protected:
    std::vector<std::string> split(const std::string& text) const override;
    std::string join(const std::vector<std::string>& pieces) const override;
};

// Words are runs of letters, digits and apostrophes. Every other visible character
// (punctuation) is its own token, every newline is a token, other spaces are dropped.
class WordTokenizer : public Tokenizer {
public:
    std::string kind() const override { return "word"; }

protected:
    std::vector<std::string> split(const std::string& text) const override;
    std::string join(const std::vector<std::string>& pieces) const override;
};

// Creates a tokenizer from its kind name ("char" or "word").
std::unique_ptr<Tokenizer> make_tokenizer(const std::string& kind);

}  // namespace ssg

#include "ssg/tokenizer.hpp"

#include <cctype>
#include <fstream>
#include <stdexcept>

#include "ssg/binary_io.hpp"

namespace ssg {

namespace {

const char kUnknownText[] = "<unk>";
const char kVocabMagic[8] = {'S', 'S', 'G', 'V', 'O', 'C', 'A', 'B'};
const std::uint32_t kVocabVersion = 1;

// cctype functions want an unsigned char; a plain (possibly negative) char is undefined behaviour.
bool is_word_char(char c) {
    unsigned char u = static_cast<unsigned char>(c);
    return std::isalnum(u) != 0 || c == '\'';
}

bool is_space_but_not_newline(char c) {
    unsigned char u = static_cast<unsigned char>(c);
    return c != '\n' && std::isspace(u) != 0;
}

}  // namespace

// ---------------------------------------------------------------- Tokenizer

Tokenizer::Tokenizer() {
    add_token(kUnknownText);  // gets id 0 == kUnknown
}

TokenId Tokenizer::add_token(const std::string& piece) {
    auto found = text_to_id_.find(piece);
    if (found != text_to_id_.end()) return found->second;

    TokenId id = static_cast<TokenId>(id_to_text_.size());
    id_to_text_.push_back(piece);
    text_to_id_.emplace(piece, id);
    return id;
}

void Tokenizer::fit(const std::string& text) {
    for (const std::string& piece : split(text)) add_token(piece);
}

std::vector<TokenId> Tokenizer::encode(const std::string& text) const {
    std::vector<std::string> pieces = split(text);
    std::vector<TokenId> ids;
    ids.reserve(pieces.size());
    for (const std::string& piece : pieces) {
        auto found = text_to_id_.find(piece);
        ids.push_back(found == text_to_id_.end() ? kUnknown : found->second);
    }
    return ids;
}

std::string Tokenizer::decode(const std::vector<TokenId>& ids) const {
    std::vector<std::string> pieces;
    pieces.reserve(ids.size());
    for (TokenId id : ids) pieces.push_back(token_text(id));
    return join(pieces);
}

const std::string& Tokenizer::token_text(TokenId id) const {
    if (id >= id_to_text_.size()) throw std::out_of_range("token id is outside the vocabulary");
    return id_to_text_[id];
}

void Tokenizer::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open for writing: " + path);

    out.write(kVocabMagic, sizeof(kVocabMagic));
    write_pod<std::uint32_t>(out, kVocabVersion);
    write_pod<std::uint32_t>(out, kind() == "char" ? 0 : 1);
    write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(id_to_text_.size()));
    for (const std::string& text : id_to_text_) {
        write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(text.size()));
        out.write(text.data(), static_cast<std::streamsize>(text.size()));
    }
    if (!out) throw std::runtime_error("failed while writing: " + path);
}

std::unique_ptr<Tokenizer> Tokenizer::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open for reading: " + path);

    char magic[sizeof(kVocabMagic)];
    in.read(magic, sizeof(magic));
    if (!in || !std::equal(magic, magic + sizeof(magic), kVocabMagic)) {
        throw std::runtime_error("not a vocabulary file: " + path);
    }
    if (read_pod<std::uint32_t>(in) != kVocabVersion) {
        throw std::runtime_error("unsupported vocabulary file version: " + path);
    }
    std::uint32_t kind_code = read_pod<std::uint32_t>(in);
    if (kind_code > 1) throw std::runtime_error("unknown tokenizer kind in: " + path);
    std::uint32_t count = read_pod<std::uint32_t>(in);

    std::unique_ptr<Tokenizer> tokenizer = make_tokenizer(kind_code == 0 ? "char" : "word");
    for (std::uint32_t i = 0; i < count; ++i) {
        std::uint32_t length = read_pod<std::uint32_t>(in);
        if (length > (1u << 20)) throw std::runtime_error("vocabulary entry too long in: " + path);
        std::string text(length, '\0');
        in.read(&text[0], static_cast<std::streamsize>(length));
        if (!in) throw std::runtime_error("unexpected end of file in: " + path);

        if (i == 0) {
            if (text != kUnknownText) throw std::runtime_error("first vocabulary entry must be <unk>");
        } else if (tokenizer->add_token(text) != i) {
            throw std::runtime_error("duplicate vocabulary entry in: " + path);
        }
    }
    return tokenizer;
}

// ------------------------------------------------------------ CharTokenizer

std::vector<std::string> CharTokenizer::split(const std::string& text) const {
    std::vector<std::string> pieces;
    pieces.reserve(text.size());
    for (char c : text) pieces.push_back(std::string(1, c));
    return pieces;
}

std::string CharTokenizer::join(const std::vector<std::string>& pieces) const {
    std::string text;
    for (const std::string& piece : pieces) text += piece;
    return text;
}

// ------------------------------------------------------------ WordTokenizer

std::vector<std::string> WordTokenizer::split(const std::string& text) const {
    std::vector<std::string> pieces;
    std::size_t i = 0;
    while (i < text.size()) {
        char c = text[i];
        if (is_word_char(c)) {
            std::size_t start = i;
            while (i < text.size() && is_word_char(text[i])) ++i;
            pieces.push_back(text.substr(start, i - start));
        } else if (is_space_but_not_newline(c)) {
            ++i;  // spaces only separate tokens, they are not tokens themselves
        } else {
            pieces.push_back(std::string(1, c));  // newline or punctuation
            ++i;
        }
    }
    return pieces;
}

std::string WordTokenizer::join(const std::vector<std::string>& pieces) const {
    std::string text;
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        const std::string& piece = pieces[i];
        bool glue_to_previous = piece.size() == 1 && std::string(".,;:!?\n").find(piece[0]) != std::string::npos;
        bool previous_is_newline = i > 0 && pieces[i - 1] == "\n";
        if (i > 0 && !glue_to_previous && !previous_is_newline) text += ' ';
        text += piece;
    }
    return text;
}

// ------------------------------------------------------------------ factory

std::unique_ptr<Tokenizer> make_tokenizer(const std::string& kind) {
    if (kind == "char") return std::make_unique<CharTokenizer>();
    if (kind == "word") return std::make_unique<WordTokenizer>();
    throw std::invalid_argument("unknown tokenizer kind: " + kind + " (use \"char\" or \"word\")");
}

}  // namespace ssg

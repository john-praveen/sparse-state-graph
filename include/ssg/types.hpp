// Small types and helpers shared by every graph store.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace ssg {

// Every token (a character or a word) is mapped to a small integer.
using TokenId = std::uint32_t;

// A state is identified by a 64-bit hash of its context (see make_key).
using StateKey = std::uint64_t;

// One outgoing edge of a state: "after this context, `token` was seen `count` times".
struct Edge {
    TokenId token;
    std::uint32_t count;
};
static_assert(sizeof(Edge) == 8, "Edge must stay 8 bytes: it is written to disk as-is");

// What a graph tells us about one state (and about one token inside it).
struct StateInfo {
    std::uint32_t total = 0;     // sum of the counts of all edges
    std::uint32_t distinct = 0;  // how many different next tokens were seen
    std::uint32_t count = 0;     // count of the token we asked about (0 if never seen)
};

// A read-only view of the edges of one state. Edges are always sorted by token.
struct EdgeRange {
    const Edge* begin = nullptr;
    const Edge* end = nullptr;
    std::size_t size() const { return static_cast<std::size_t>(end - begin); }
};

// Turn a context (the last `length` tokens) into a state key.
// The same tokens always give the same key; different contexts give different keys
// with overwhelming probability (two contexts clash with chance ~ 1 / 2^64).
inline StateKey make_key(const TokenId* tokens, std::size_t length) {
    std::uint64_t h = 0xcbf29ce484222325ULL ^ length;  // start value, mixed with the length
    for (std::size_t i = 0; i < length; ++i) {
        h ^= tokens[i];
        h *= 0x100000001b3ULL;  // FNV-1a prime
    }
    // Final scramble (the "splitmix64" finisher) so that all bits of the key
    // depend on all the tokens. The compact graph relies on this.
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27;
    h *= 0x94d049bb133111ebULL;
    h ^= h >> 31;
    return h;
}

// Add two counts without wrapping around past 2^32 - 1.
inline std::uint32_t add_saturating(std::uint32_t a, std::uint32_t b) {
    std::uint64_t sum = static_cast<std::uint64_t>(a) + b;
    return sum > UINT32_MAX ? UINT32_MAX : static_cast<std::uint32_t>(sum);
}

// Binary search in a sorted edge list. Returns nullptr if the token is not there.
inline const Edge* find_edge(const Edge* begin, const Edge* end, TokenId token) {
    const Edge* it = std::lower_bound(
        begin, end, token, [](const Edge& e, TokenId t) { return e.token < t; });
    return (it != end && it->token == token) ? it : nullptr;
}

}  // namespace ssg

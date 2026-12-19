// The sparse state graph, stored in a hash map. Simple and fast to update.
#pragma once

#include <string>
#include <unordered_map>
#include <vector>

#include "ssg/types.hpp"

namespace ssg {

class Graph {
public:
    // One state = one context. It stores the edges that leave it.
    struct State {
        std::uint32_t total = 0;  // sum of all edge counts
        std::vector<Edge> edges;  // sorted by token
    };

    // `max_order` is the longest context we keep (in tokens). 0 means "no context",
    // which is just a table of how often each token occurs.
    explicit Graph(std::size_t max_order) : max_order_(max_order) {}

    std::size_t max_order() const { return max_order_; }
    std::size_t num_states() const { return states_.size(); }
    std::size_t num_edges() const { return num_edges_; }

    // The online update: "after the context with this key, `token` was seen `amount` more times".
    // Returns true if this created a new edge (the token was never seen in this state before).
    bool add(StateKey key, TokenId token, std::uint32_t amount = 1);

    // Fills `info` for the state and the token. Returns false if the state does not exist.
    bool lookup(StateKey key, TokenId token, StateInfo& info) const;

    // The edges of one state (empty range if the state does not exist).
    EdgeRange edges(StateKey key) const;

    // Calls f(token, count) for every edge of the state.
    template <class F>
    void for_each_edge(StateKey key, F&& f) const {
        EdgeRange range = edges(key);
        for (const Edge* e = range.begin; e != range.end; ++e) f(e->token, e->count);
    }

    // Adds all the counts of `other` into this graph. Both graphs must use the same
    // tokenizer vocabulary (ids must mean the same tokens) and the same max_order.
    void merge(const Graph& other);

    // A rough estimate of the heap memory used, in bytes (see the .cpp for what is counted).
    std::size_t memory_bytes() const;

    // Binary snapshot on disk. See compact_graph.hpp for the file format.
    void save(const std::string& path) const;
    static Graph load(const std::string& path);

    // Read access to every state (used by snapshots, merge and tests).
    const std::unordered_map<StateKey, State>& states() const { return states_; }

private:
    std::size_t max_order_;
    std::size_t num_edges_ = 0;
    std::unordered_map<StateKey, State> states_;
};

}  // namespace ssg

// A graph that can learn online but is mostly stored compactly.
//
//   base_   : CompactGraph  - big, read-only, small in memory
//   delta_  : Graph         - small hash map that takes all new updates
//
// Reads look in both and combine the answers. When the delta grows too large,
// compact() folds it into a fresh base and starts an empty delta.
#pragma once

#include <unordered_map>

#include "ssg/compact_graph.hpp"
#include "ssg/graph.hpp"

namespace ssg {

class HybridGraph {
public:
    // The delta is folded into the base once it has at least `min_delta_edges` edges
    // AND at least half as many edges as the base. The second rule keeps the total
    // compaction work proportional to the data (each edge is copied O(1) times on average).
    explicit HybridGraph(std::size_t max_order, std::size_t min_delta_edges = 100000)
        : base_(max_order), delta_(max_order), min_delta_edges_(min_delta_edges) {}

    std::size_t max_order() const { return delta_.max_order(); }
    std::size_t num_edges() const;  // counts an edge twice if it is in both parts
    std::size_t num_compactions() const { return num_compactions_; }
    std::size_t memory_bytes() const;

    void add(StateKey key, TokenId token, std::uint32_t amount = 1);
    bool lookup(StateKey key, TokenId token, StateInfo& info) const;

    // Calls f(token, count) for the edges in the base, then for the edges in the delta.
    // A token that lives in both parts is reported twice.
    template <class F>
    void for_each_edge(StateKey key, F&& f) const {
        base_.for_each_edge(key, f);
        delta_.for_each_edge(key, f);
    }

    // Folds the delta into the base now.
    void compact();

    const CompactGraph& base() const { return base_; }
    const Graph& delta() const { return delta_; }

private:
    CompactGraph base_;
    Graph delta_;
    std::size_t min_delta_edges_;
    std::size_t num_compactions_ = 0;

    // For each state: how many of the delta's edges are tokens the base has never seen.
    // A lookup needs "how many different next tokens in total?" = base's count + this number.
    // Keeping it up to date when edges are created makes lookups O(log n); recomputing it
    // by walking both edge lists on every lookup was O(edges) and made big states very slow.
    std::unordered_map<StateKey, std::uint32_t> novel_edges_;
};

}  // namespace ssg

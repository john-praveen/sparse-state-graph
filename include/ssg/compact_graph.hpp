// A read-only, compact copy of a graph in "CSR" layout (compressed sparse row).
//
//   keys_     : [k0 k1 k2 ...]            sorted state keys
//   offsets_  : [0  3  4  9 ...]          state i owns edges_[offsets_[i] .. offsets_[i+1])
//   edges_    : [(tok,cnt) (tok,cnt) ...] all edges of all states, one after the other
//
// No pointers and no per-state allocations, so it is small and cache friendly.
// It cannot be updated in place; to add data, build a new one with CompactGraph::build().
// The same arrays are what we write to disk, so this is also the snapshot format.
#pragma once

#include <string>
#include <vector>

#include "ssg/types.hpp"

namespace ssg {

class Graph;

class CompactGraph {
public:
    explicit CompactGraph(std::size_t max_order = 0) : max_order_(max_order) { offsets_.push_back(0); }

    // New snapshot = everything in `base` plus everything in `extra` (counts are added).
    static CompactGraph build(const CompactGraph& base, const Graph& extra);
    static CompactGraph from_graph(const Graph& graph);
    Graph to_graph() const;

    std::size_t max_order() const { return max_order_; }
    std::size_t num_states() const { return keys_.size(); }
    std::size_t num_edges() const { return edges_.size(); }

    bool lookup(StateKey key, TokenId token, StateInfo& info) const;
    EdgeRange edges(StateKey key) const;

    template <class F>
    void for_each_edge(StateKey key, F&& f) const {
        EdgeRange range = edges(key);
        for (const Edge* e = range.begin; e != range.end; ++e) f(e->token, e->count);
    }

    // Exact size of the arrays, in bytes.
    std::size_t memory_bytes() const;

    void save(const std::string& path) const;
    static CompactGraph load(const std::string& path);

    // To find a state we binary-search the sorted keys. The "bucket index" is a small
    // table that jumps straight to the right neighbourhood of keys first, which makes the
    // search much shorter. It is on by default; the switch exists so the benchmark can
    // show before/after numbers.
    void set_use_bucket_index(bool on) { use_bucket_index_ = on; }

private:
    static constexpr std::size_t kNotFound = static_cast<std::size_t>(-1);

    std::size_t find_state(StateKey key) const;
    void build_bucket_index();
    void add_state(StateKey key, const Edge* a_begin, const Edge* a_end, const Edge* b_begin, const Edge* b_end);

    std::size_t max_order_;
    std::vector<StateKey> keys_;
    std::vector<std::uint32_t> offsets_;  // keys_.size() + 1 entries
    std::vector<std::uint32_t> totals_;   // sum of edge counts per state (not stored on disk)
    std::vector<Edge> edges_;

    // The bucket index (rebuilt after build() and load(); never stored on disk).
    bool use_bucket_index_ = true;
    unsigned index_shift_ = 63;
    std::vector<std::uint32_t> bucket_start_;
};

}  // namespace ssg

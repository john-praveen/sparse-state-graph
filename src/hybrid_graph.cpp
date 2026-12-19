#include "ssg/hybrid_graph.hpp"

#include <utility>

namespace ssg {

std::size_t HybridGraph::num_edges() const {
    return base_.num_edges() + delta_.num_edges();
}

std::size_t HybridGraph::memory_bytes() const {
    // the novel-edge table: roughly key + counter + node pointer per entry, plus the buckets
    std::size_t table = novel_edges_.size() * (sizeof(StateKey) + sizeof(std::uint32_t) + 2 * sizeof(void*)) +
                        novel_edges_.bucket_count() * sizeof(void*);
    return base_.memory_bytes() + delta_.memory_bytes() + table;
}

void HybridGraph::add(StateKey key, TokenId token, std::uint32_t amount) {
    bool new_in_delta = delta_.add(key, token, amount);
    if (new_in_delta) {
        StateInfo in_base;
        if (!base_.lookup(key, token, in_base) || in_base.count == 0) ++novel_edges_[key];
    }
    if (delta_.num_edges() >= min_delta_edges_ && delta_.num_edges() * 2 >= base_.num_edges()) {
        compact();
    }
}

void HybridGraph::compact() {
    if (delta_.num_edges() == 0) return;
    base_ = CompactGraph::build(base_, delta_);  // the new snapshot replaces the old one
    delta_ = Graph(base_.max_order());           // and the delta starts again empty
    novel_edges_.clear();
    ++num_compactions_;
}

bool HybridGraph::lookup(StateKey key, TokenId token, StateInfo& info) const {
    StateInfo in_base, in_delta;
    bool found_base = base_.lookup(key, token, in_base);
    bool found_delta = delta_.lookup(key, token, in_delta);
    if (!found_base && !found_delta) return false;
    if (!found_delta) { info = in_base; return true; }
    if (!found_base) { info = in_delta; return true; }

    info.total = add_saturating(in_base.total, in_delta.total);
    info.count = add_saturating(in_base.count, in_delta.count);

    // Tokens that are in both parts must count once as "distinct": the base's distinct tokens
    // plus the delta's tokens that the base does not have.
    auto novel = novel_edges_.find(key);
    info.distinct = in_base.distinct + (novel == novel_edges_.end() ? 0 : novel->second);
    return true;
}

}  // namespace ssg

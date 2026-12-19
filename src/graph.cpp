#include "ssg/graph.hpp"

#include <stdexcept>

#include "ssg/compact_graph.hpp"

namespace ssg {

bool Graph::add(StateKey key, TokenId token, std::uint32_t amount) {
    if (amount == 0) return false;  // do not create empty states

    State& state = states_[key];  // creates the state if it is new

    // Edges are kept sorted by token, so we can binary search and insert in place.
    auto it = std::lower_bound(state.edges.begin(), state.edges.end(), token,
                               [](const Edge& e, TokenId t) { return e.token < t; });
    bool is_new_edge = !(it != state.edges.end() && it->token == token);
    if (is_new_edge) {
        state.edges.insert(it, Edge{token, amount});
        ++num_edges_;
    } else {
        it->count = add_saturating(it->count, amount);
    }
    state.total = add_saturating(state.total, amount);
    return is_new_edge;
}

bool Graph::lookup(StateKey key, TokenId token, StateInfo& info) const {
    auto found = states_.find(key);
    if (found == states_.end()) return false;

    const State& state = found->second;
    const Edge* edge = find_edge(state.edges.data(), state.edges.data() + state.edges.size(), token);
    info.total = state.total;
    info.distinct = static_cast<std::uint32_t>(state.edges.size());
    info.count = edge ? edge->count : 0;
    return true;
}

EdgeRange Graph::edges(StateKey key) const {
    auto found = states_.find(key);
    if (found == states_.end()) return EdgeRange{};
    const std::vector<Edge>& list = found->second.edges;
    return EdgeRange{list.data(), list.data() + list.size()};
}

void Graph::merge(const Graph& other) {
    if (other.max_order_ != max_order_) {
        throw std::invalid_argument("cannot merge graphs with different max_order");
    }
    for (const auto& entry : other.states_) {
        for (const Edge& edge : entry.second.edges) add(entry.first, edge.token, edge.count);
    }
}

// Counts the hash-map nodes, the bucket array and the edge arrays.
// It does not count the allocator's own bookkeeping, so the real number is somewhat higher.
std::size_t Graph::memory_bytes() const {
    using Node = std::pair<const StateKey, State>;
    std::size_t bytes = states_.size() * (sizeof(Node) + sizeof(void*));  // node + "next" pointer
    bytes += states_.bucket_count() * sizeof(void*);
    for (const auto& entry : states_) bytes += entry.second.edges.capacity() * sizeof(Edge);
    return bytes;
}

void Graph::save(const std::string& path) const {
    CompactGraph::from_graph(*this).save(path);
}

Graph Graph::load(const std::string& path) {
    return CompactGraph::load(path).to_graph();
}

}  // namespace ssg

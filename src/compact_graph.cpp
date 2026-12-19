#include "ssg/compact_graph.hpp"

#include <fstream>
#include <stdexcept>

#include "ssg/binary_io.hpp"
#include "ssg/graph.hpp"

namespace ssg {

namespace {

// File layout (version 1):
//   char     magic[8] = "SSGGRAPH"
//   uint32   version
//   uint32   max_order
//   uint64   num_states
//   uint64   num_edges
//   uint64   keys[num_states]
//   uint32   offsets[num_states + 1]
//   Edge     edges[num_edges]            (token uint32, count uint32)
const char kMagic[8] = {'S', 'S', 'G', 'G', 'R', 'A', 'P', 'H'};
const std::uint32_t kVersion = 1;
const std::uint64_t kHeaderBytes = 8 + 4 + 4 + 8 + 8;

}  // namespace

// Appends one state to the arrays. Its edges are the merge of two sorted edge lists
// (a and b); tokens that appear in both get their counts added. Pass an empty list
// for "b" to simply copy a state.
void CompactGraph::add_state(StateKey key, const Edge* a, const Edge* a_end, const Edge* b, const Edge* b_end) {
    std::size_t first_edge = edges_.size();
    while (a != a_end || b != b_end) {
        if (b == b_end || (a != a_end && a->token < b->token)) {
            edges_.push_back(*a++);
        } else if (a == a_end || b->token < a->token) {
            edges_.push_back(*b++);
        } else {
            edges_.push_back(Edge{a->token, add_saturating(a->count, b->count)});
            ++a;
            ++b;
        }
    }
    if (edges_.size() > UINT32_MAX) throw std::length_error("too many edges for a compact graph");

    std::uint32_t total = 0;
    for (std::size_t i = first_edge; i < edges_.size(); ++i) total = add_saturating(total, edges_[i].count);

    keys_.push_back(key);
    totals_.push_back(total);
    offsets_.push_back(static_cast<std::uint32_t>(edges_.size()));
}

CompactGraph CompactGraph::build(const CompactGraph& base, const Graph& extra) {
    if (base.max_order_ != extra.max_order()) {
        throw std::invalid_argument("graphs have different max_order");
    }

    // The hash map has no order, so sort its states by key first.
    std::vector<std::pair<StateKey, const Graph::State*>> added;
    added.reserve(extra.num_states());
    for (const auto& entry : extra.states()) added.emplace_back(entry.first, &entry.second);
    std::sort(added.begin(), added.end(),
              [](const auto& x, const auto& y) { return x.first < y.first; });

    CompactGraph result(base.max_order_);
    result.keys_.reserve(base.keys_.size() + added.size());
    result.totals_.reserve(base.keys_.size() + added.size());
    result.offsets_.reserve(base.keys_.size() + added.size() + 1);
    result.edges_.reserve(base.edges_.size() + extra.num_edges());

    // Walk both sorted lists at the same time (like the merge step of merge sort).
    std::size_t i = 0, j = 0;
    const std::size_t nb = base.keys_.size(), na = added.size();
    while (i < nb || j < na) {
        EdgeRange from_base, from_extra;
        StateKey key;
        bool use_base = (j == na) || (i < nb && base.keys_[i] < added[j].first);
        bool use_extra = (i == nb) || (j < na && added[j].first < base.keys_[i]);
        if (use_base) {
            key = base.keys_[i];
            from_base = EdgeRange{base.edges_.data() + base.offsets_[i], base.edges_.data() + base.offsets_[i + 1]};
            ++i;
        } else if (use_extra) {
            key = added[j].first;
            const std::vector<Edge>& list = added[j].second->edges;
            from_extra = EdgeRange{list.data(), list.data() + list.size()};
            ++j;
        } else {  // the state exists on both sides
            key = base.keys_[i];
            from_base = EdgeRange{base.edges_.data() + base.offsets_[i], base.edges_.data() + base.offsets_[i + 1]};
            const std::vector<Edge>& list = added[j].second->edges;
            from_extra = EdgeRange{list.data(), list.data() + list.size()};
            ++i;
            ++j;
        }
        result.add_state(key, from_base.begin, from_base.end, from_extra.begin, from_extra.end);
    }

    result.build_bucket_index();
    result.use_bucket_index_ = base.use_bucket_index_;
    return result;
}

CompactGraph CompactGraph::from_graph(const Graph& graph) {
    return build(CompactGraph(graph.max_order()), graph);
}

Graph CompactGraph::to_graph() const {
    Graph graph(max_order_);
    for (std::size_t i = 0; i < keys_.size(); ++i) {
        for (std::uint32_t e = offsets_[i]; e < offsets_[i + 1]; ++e) {
            graph.add(keys_[i], edges_[e].token, edges_[e].count);
        }
    }
    return graph;
}

// ------------------------------------------------------------------- lookup

void CompactGraph::build_bucket_index() {
    bucket_start_.clear();
    if (keys_.empty()) return;

    // About two states per bucket. Keys are hashes, so they spread evenly over the buckets.
    unsigned bits = 1;
    while (bits < 24 && (std::size_t(1) << bits) * 2 < keys_.size()) ++bits;
    index_shift_ = 64 - bits;

    std::size_t bucket_count = std::size_t(1) << bits;
    bucket_start_.assign(bucket_count + 1, 0);
    std::size_t i = 0;
    for (std::size_t b = 0; b <= bucket_count; ++b) {
        // bucket_start_[b] = index of the first key that belongs to bucket b or later
        while (i < keys_.size() && (keys_[i] >> index_shift_) < b) ++i;
        bucket_start_[b] = static_cast<std::uint32_t>(i);
    }
}

std::size_t CompactGraph::find_state(StateKey key) const {
    if (keys_.empty()) return kNotFound;

    std::size_t lo = 0, hi = keys_.size();
    if (use_bucket_index_ && !bucket_start_.empty()) {
        std::size_t bucket = static_cast<std::size_t>(key >> index_shift_);
        lo = bucket_start_[bucket];
        hi = bucket_start_[bucket + 1];
    }
    const StateKey* first = keys_.data() + lo;
    const StateKey* last = keys_.data() + hi;
    const StateKey* it = std::lower_bound(first, last, key);
    if (it == last || *it != key) return kNotFound;
    return static_cast<std::size_t>(it - keys_.data());
}

EdgeRange CompactGraph::edges(StateKey key) const {
    std::size_t i = find_state(key);
    if (i == kNotFound) return EdgeRange{};
    return EdgeRange{edges_.data() + offsets_[i], edges_.data() + offsets_[i + 1]};
}

bool CompactGraph::lookup(StateKey key, TokenId token, StateInfo& info) const {
    std::size_t i = find_state(key);
    if (i == kNotFound) return false;

    const Edge* begin = edges_.data() + offsets_[i];
    const Edge* end = edges_.data() + offsets_[i + 1];
    const Edge* edge = find_edge(begin, end, token);
    info.total = totals_[i];
    info.distinct = static_cast<std::uint32_t>(end - begin);
    info.count = edge ? edge->count : 0;
    return true;
}

std::size_t CompactGraph::memory_bytes() const {
    return keys_.size() * sizeof(StateKey) + offsets_.size() * sizeof(std::uint32_t) +
           totals_.size() * sizeof(std::uint32_t) + edges_.size() * sizeof(Edge) +
           bucket_start_.size() * sizeof(std::uint32_t);
}

// -------------------------------------------------------------- persistence

void CompactGraph::save(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot open for writing: " + path);

    out.write(kMagic, sizeof(kMagic));
    write_pod<std::uint32_t>(out, kVersion);
    write_pod<std::uint32_t>(out, static_cast<std::uint32_t>(max_order_));
    write_pod<std::uint64_t>(out, keys_.size());
    write_pod<std::uint64_t>(out, edges_.size());
    write_array(out, keys_);
    write_array(out, offsets_);
    write_array(out, edges_);
    if (!out) throw std::runtime_error("failed while writing: " + path);
}

CompactGraph CompactGraph::load(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open for reading: " + path);

    in.seekg(0, std::ios::end);
    std::uint64_t file_size = static_cast<std::uint64_t>(in.tellg());
    in.seekg(0, std::ios::beg);
    if (file_size < kHeaderBytes) throw std::runtime_error("file too small to be a graph: " + path);

    char magic[sizeof(kMagic)];
    in.read(magic, sizeof(magic));
    if (!in || !std::equal(magic, magic + sizeof(magic), kMagic)) {
        throw std::runtime_error("not a graph file: " + path);
    }
    if (read_pod<std::uint32_t>(in) != kVersion) throw std::runtime_error("unsupported graph file version: " + path);
    std::uint32_t max_order = read_pod<std::uint32_t>(in);
    std::uint64_t num_states = read_pod<std::uint64_t>(in);
    std::uint64_t num_edges = read_pod<std::uint64_t>(in);

    // Check the sizes against the real file size before allocating anything.
    if (num_states > UINT32_MAX || num_edges > UINT32_MAX) throw std::runtime_error("corrupt graph file (sizes)");
    std::uint64_t expected = kHeaderBytes + 8 * num_states + 4 * (num_states + 1) + 8 * num_edges;
    if (expected != file_size) throw std::runtime_error("corrupt graph file (size mismatch): " + path);

    CompactGraph graph(max_order);
    graph.keys_ = read_array<StateKey>(in, num_states);
    graph.offsets_ = read_array<std::uint32_t>(in, num_states + 1);
    graph.edges_ = read_array<Edge>(in, num_edges);

    // Never trust a file: check the structure so later lookups cannot read out of bounds.
    if (graph.offsets_.front() != 0 || graph.offsets_.back() != num_edges) {
        throw std::runtime_error("corrupt graph file (offsets)");
    }
    graph.totals_.resize(num_states);
    for (std::size_t i = 0; i < num_states; ++i) {
        if (i > 0 && graph.keys_[i - 1] >= graph.keys_[i]) throw std::runtime_error("corrupt graph file (key order)");
        if (graph.offsets_[i] >= graph.offsets_[i + 1]) throw std::runtime_error("corrupt graph file (empty state)");
        std::uint32_t total = 0;
        for (std::uint32_t e = graph.offsets_[i]; e < graph.offsets_[i + 1]; ++e) {
            if (e > graph.offsets_[i] && graph.edges_[e - 1].token >= graph.edges_[e].token) {
                throw std::runtime_error("corrupt graph file (edge order)");
            }
            total = add_saturating(total, graph.edges_[e].count);
        }
        graph.totals_[i] = total;
    }

    graph.build_bucket_index();
    return graph;
}

}  // namespace ssg

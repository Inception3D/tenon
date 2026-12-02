// Connectivity-constrained Ward agglomerative clustering.
//
// A re-implementation of sklearn.cluster._agglomerative.ward_tree (structured branch; verified
// against sklearn 1.6.1 / 1.7.2 / 1.8.0) that produces the SAME dendrogram, merge for merge:
//   * same Ward cost, same float64 operations in the same order
//       n  = (m1[r] * m1[c]) / (m1[r] + m1[c])
//       pa = sum_f (m2[r,f]/m1[r] - m2[c,f]/m1[c])^2      (sequential, f = 0..d-1)
//       cost = pa * n
//     m2/m1 is cached per cluster (the quotient is deterministic). For a LEAF it is X itself
//     (x/1.0 == x, and float32 -> float64 is exact), so leaves are read straight from the caller's
//     X in its own dtype: half the memory traffic for float32 input, still bit-identical.
//   * same priority order: heap key is the tuple (cost, i, j) compared lexicographically, exactly
//     like Python's heapq on sklearn's (inertia, row, col) tuples; i is always the larger node id
//   * same merge numbering: the m-th merge creates node n+m; children row = (j, i) = sklearn's
//     reversed (i, j)
//
// What is different is only the cost model:
//   * sklearn clears an O(n) `not_visited` array on EVERY merge (O(n^2) total); here a stamp array
//   * sklearn walks parent chains without compression; here union-find with path halving
//   * sklearn's heap is a Python list of tuples (~100 B each, never compacted); here 16-byte
//     structs, compacted when stale entries dominate (dropping entries that would be skipped
//     anyway cannot change which valid entry pops next)
//   * moments are stored only for live MERGED clusters (<= n/2 of them), in a recycled slot pool
//   * the feature sums of 8 pairs are interleaved (each still strictly sequential over f) so
//     their add chains overlap instead of serialising on latency
//
// Build: see __init__.py (g++ -O3 -fopenmp -ffp-contract=off). -ffp-contract=off and no
// -ffast-math are REQUIRED for bit-exactness: FMA contraction or reassociating the feature sum
// changes the last bits of the cost and therefore tie-breaking.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct Entry {
    double v;
    int32_t i;  // larger node id
    int32_t j;  // smaller node id
};

// std heap algorithms build a MAX-heap w.r.t. `less`; invert to get heapq's min-heap order.
struct Greater {
    bool operator()(const Entry& a, const Entry& b) const {
        if (a.v != b.v) return a.v > b.v;
        if (a.i != b.i) return a.i > b.i;
        return a.j > b.j;
    }
};

inline int32_t find_root(std::vector<int32_t>& parent, int32_t x) {
    while (parent[x] != x) {
        parent[x] = parent[parent[x]];
        x = parent[x];
    }
    return x;
}

// One pair to evaluate: row pointers, cluster sizes, and where the result goes.
template <typename A, typename B>
struct Pair {
    const A* r;
    const B* c;
    double mr, mc;
    int64_t out;
};

template <typename A, typename B, int W>
inline void cost_block(const Pair<A, B>* p, int64_t d, double* out) {
    double acc[W];
    for (int w = 0; w < W; ++w) acc[w] = 0.0;
    for (int64_t f = 0; f < d; ++f) {
        for (int w = 0; w < W; ++w) {
            const double t = (double)p[w].r[f] - (double)p[w].c[f];
            acc[w] += t * t;
        }
    }
    for (int w = 0; w < W; ++w)
        out[p[w].out] = acc[w] * ((p[w].mr * p[w].mc) / (p[w].mr + p[w].mc));
}

template <typename A, typename B>
inline void cost_pairs(const Pair<A, B>* p, int64_t m, int64_t d, double* out) {
    int64_t q = 0;
    for (; q + 8 <= m; q += 8) cost_block<A, B, 8>(p + q, d, out);
    for (; q < m; ++q) cost_block<A, B, 1>(p + q, d, out);
}

template <typename T>
int64_t ward_tree_impl(int64_t n, int64_t d, const T* X, const int64_t* indptr,
                       const int64_t* indices, int64_t* children, double* dist, int n_threads,
                       int64_t* stats) {
    if (n < 1) return 0;
    const int64_t n_nodes = 2 * n - 1;
    const int64_t pool = n / 2 + 1;  // live merged clusters are disjoint, >= 2 leaves each

    std::vector<double> m1(pool), m2(pool * d), cent(pool * d);
    std::vector<int32_t> free_slots;
    free_slots.reserve(pool);
    for (int64_t s = pool - 1; s >= 0; --s) free_slots.push_back((int32_t)s);
    std::vector<int32_t> slot(n_nodes, -1), parent(n_nodes), stamp(n_nodes, -1);
    std::vector<uint8_t> used(n_nodes, 1);
    for (int64_t v = 0; v < n_nodes; ++v) parent[v] = (int32_t)v;

    auto leaf_row = [&](int64_t v) { return X + v * d; };
    auto node_row = [&](int64_t v) { return &cent[(int64_t)slot[v] * d]; };
    auto size_of = [&](int64_t v) { return v < n ? 1.0 : m1[slot[v]]; };

    // ---- initial edges: all leaf-leaf ------------------------------------------------------
    std::vector<std::vector<int32_t>> A(n_nodes);
    std::vector<Pair<T, T>> init;
    init.reserve((size_t)indptr[n] / 2 + 1);
    std::vector<Entry> heap;
    heap.reserve((size_t)indptr[n] / 2 + 1);
    for (int64_t r = 0; r < n; ++r) {
        auto& row = A[r];
        row.reserve(indptr[r + 1] - indptr[r]);
        for (int64_t p = indptr[r]; p < indptr[r + 1]; ++p) {
            const int64_t c = indices[p];
            if (c == r) continue;
            row.push_back((int32_t)c);
            if (c < r) {
                init.push_back({leaf_row(r), leaf_row(c), 1.0, 1.0, (int64_t)heap.size()});
                heap.push_back({0.0, (int32_t)r, (int32_t)c});
            }
        }
    }
#ifdef _OPENMP
    if (n_threads > 1) omp_set_num_threads(n_threads);
#endif
    {
        const int64_t n_init = (int64_t)init.size(), CH = 4096;
        std::vector<double> ev(n_init);
        // `out` indices are global; cost_pairs writes ev[p.out]
#pragma omp parallel for schedule(static) if (n_threads > 1)
        for (int64_t s0 = 0; s0 < n_init; s0 += CH)
            cost_pairs(&init[s0], std::min(CH, n_init - s0), d, ev.data());
        for (int64_t e = 0; e < n_init; ++e) heap[e].v = ev[e];
        std::vector<Pair<T, T>>().swap(init);
    }
    std::make_heap(heap.begin(), heap.end(), Greater());
    size_t compact_at = std::max<size_t>(4 * heap.size(), 1 << 20);
    stats[0] = (int64_t)heap.size();

    std::vector<int32_t> nbr;
    std::vector<double> ini;
    std::vector<Pair<double, T>> to_leaf;
    std::vector<Pair<double, double>> to_node;
    int64_t merges = 0;
    for (int64_t k = n; k < n_nodes; ++k) {
        Entry e;
        for (;;) {
            if (heap.empty()) return merges;
            std::pop_heap(heap.begin(), heap.end(), Greater());
            e = heap.back();
            heap.pop_back();
            ++stats[2];
            if (used[e.i] && used[e.j]) break;
        }
        const int32_t i = e.i, j = e.j;
        parent[i] = parent[j] = (int32_t)k;
        used[i] = used[j] = 0;
        children[2 * merges] = j;  // sklearn reverses (i, j)
        children[2 * merges + 1] = i;
        if (dist) dist[merges] = std::sqrt(2.0 * e.v);
        ++merges;

        // ---- moments of k = i + j (sklearn: m2[k] = m2[i] + m2[j]) ---------------------------
        const double mk = size_of(i) + size_of(j);
        const int32_t s = free_slots.back();
        free_slots.pop_back();
        double* ms = &m2[(int64_t)s * d];
        double* cs = &cent[(int64_t)s * d];
        if (i >= n && j >= n) {
            const double* a = &m2[(int64_t)slot[i] * d];
            const double* b = &m2[(int64_t)slot[j] * d];
            for (int64_t f = 0; f < d; ++f) ms[f] = a[f] + b[f];
        } else if (i >= n) {  // j is a leaf (i > j always, so i can't be the only leaf)
            const double* a = &m2[(int64_t)slot[i] * d];
            const T* b = leaf_row(j);
            for (int64_t f = 0; f < d; ++f) ms[f] = a[f] + (double)b[f];
        } else {
            const T* a = leaf_row(i);
            const T* b = leaf_row(j);
            for (int64_t f = 0; f < d; ++f) ms[f] = (double)a[f] + (double)b[f];
        }
        for (int64_t f = 0; f < d; ++f) cs[f] = ms[f] / mk;
        m1[s] = mk;
        slot[k] = s;
        if (i >= n) free_slots.push_back(slot[i]);
        if (j >= n) free_slots.push_back(slot[j]);

        // ---- live neighbours of k = distinct roots of A[i] u A[j], minus k ------------------
        nbr.clear();
        stamp[k] = (int32_t)k;
        for (const std::vector<int32_t>* lst : {&A[i], &A[j]}) {
            stats[3] += (int64_t)lst->size();
            for (const int32_t v : *lst) {
                const int32_t r = find_root(parent, v);
                if (stamp[r] != k) {
                    stamp[r] = (int32_t)k;
                    nbr.push_back(r);
                }
            }
        }
        std::vector<int32_t>().swap(A[i]);
        std::vector<int32_t>().swap(A[j]);
        for (int32_t c : nbr) A[c].push_back((int32_t)k);

        // ---- Ward cost from k to each neighbour (leaf / merged groups, results by index) -----
        const int64_t m = (int64_t)nbr.size();
        stats[1] += m;
        ini.resize(m);
        to_leaf.clear();
        to_node.clear();
        for (int64_t q = 0; q < m; ++q) {
            const int32_t c = nbr[q];
            if (c < n) to_leaf.push_back({cs, leaf_row(c), mk, 1.0, q});
            else to_node.push_back({cs, node_row(c), mk, m1[slot[c]], q});
        }
        if (n_threads > 1 && m * d >= 262144) {
            const int64_t nl = (int64_t)to_leaf.size(), nn = (int64_t)to_node.size();
#pragma omp parallel for schedule(static)
            for (int64_t b = 0; b < (nl + 7) / 8 + (nn + 7) / 8; ++b) {
                if (b < (nl + 7) / 8) cost_pairs(&to_leaf[8 * b], std::min<int64_t>(8, nl - 8 * b), d, ini.data());
                else {
                    const int64_t bb = b - (nl + 7) / 8;
                    cost_pairs(&to_node[8 * bb], std::min<int64_t>(8, nn - 8 * bb), d, ini.data());
                }
            }
        } else {
            cost_pairs(to_leaf.data(), (int64_t)to_leaf.size(), d, ini.data());
            cost_pairs(to_node.data(), (int64_t)to_node.size(), d, ini.data());
        }
        for (int64_t q = 0; q < m; ++q) {
            heap.push_back({ini[q], (int32_t)k, nbr[q]});
            std::push_heap(heap.begin(), heap.end(), Greater());
        }
        A[k] = nbr;

        stats[4] = std::max<int64_t>(stats[4], (int64_t)heap.size());
        if (heap.size() > compact_at) {
            heap.erase(std::remove_if(heap.begin(), heap.end(),
                                      [&](const Entry& x) { return !(used[x.i] && used[x.j]); }),
                       heap.end());
            std::make_heap(heap.begin(), heap.end(), Greater());
            compact_at = std::max<size_t>(4 * heap.size(), 1 << 20);
        }
    }
    return merges;
}

}  // namespace

extern "C" {

// Work counters of the last ward_tree call (diagnostics only):
// [initial edges, cost evaluations in merges, heap pops, adjacency entries scanned, peak heap]
static int64_t g_stats[5];
void ward_last_stats_c(int64_t* out) { for (int q = 0; q < 5; ++q) out[q] = g_stats[q]; }

// Returns the number of merges performed (n-1 for a connected graph; fewer means the heap ran
// dry, i.e. the graph was disconnected -- the Python wrapper bridges components first).
//   X        [n, d] float32 (ward_tree_f32_c) or float64 (ward_tree_f64_c), C-contiguous
//   indptr   [n+1] int64, indices [nnz] int64 : symmetric CSR structure, any order, self loops ok
//   children [(n-1), 2] int64 out
//   dist     [(n-1)] float64 out or nullptr : sqrt(2 * cost), as sklearn's distances_
int64_t ward_tree_f32_c(int64_t n, int64_t d, const float* X, const int64_t* indptr,
                        const int64_t* indices, int64_t* children, double* dist, int n_threads) {
    for (int q = 0; q < 5; ++q) g_stats[q] = 0;
    return ward_tree_impl<float>(n, d, X, indptr, indices, children, dist, n_threads, g_stats);
}

int64_t ward_tree_f64_c(int64_t n, int64_t d, const double* X, const int64_t* indptr,
                        const int64_t* indices, int64_t* children, double* dist, int n_threads) {
    for (int q = 0; q < 5; ++q) g_stats[q] = 0;
    return ward_tree_impl<double>(n, d, X, indptr, indices, children, dist, n_threads, g_stats);
}

// Root node id of every leaf after replaying the first `n_merges` merges of `children`.
void cut_roots_c(int64_t n, const int64_t* children, int64_t n_merges, int64_t* roots) {
    std::vector<int32_t> parent(2 * n - 1);
    for (int64_t v = 0; v < 2 * n - 1; ++v) parent[v] = (int32_t)v;
    for (int64_t m = 0; m < n_merges; ++m) {
        parent[children[2 * m]] = (int32_t)(n + m);
        parent[children[2 * m + 1]] = (int32_t)(n + m);
    }
    for (int64_t v = 0; v < n; ++v) roots[v] = find_root(parent, (int32_t)v);
}

}  // extern "C"

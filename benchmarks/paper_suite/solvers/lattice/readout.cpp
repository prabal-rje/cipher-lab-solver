// Read-only Viterbi dynamic program for the SDK's prepared log weights.
// Keep the original iteration order and strict first-maximum tie rule.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>
namespace {
using Index = std::int32_t;
constexpr double missing = -std::numeric_limits<double>::infinity();

struct Link {
    Index prev, width, unit, code;
};
struct Model {
    Index contexts, slots, width, null_unit;
    const Index *code, *slot_start, *slot_ids, *unit, *dst;
    const double *log_trans, *log_out, *log_null, *null_emit;
    const Index *range_begin, *indices;
    const double *escape;
};
struct Chart {
    std::vector<double> score, maximum;
    std::vector<Link> step;
    std::vector<Index> stamp, source;
    Chart(Index n, Index q)
        : score(n, missing), maximum(q), step(n), stamp(q, -1), source(q) {}
    void relax(Index pos, double candidate, Link link) {
        if (candidate > score[pos]) {
            score[pos] = candidate;
            step[pos] = link;
        }
    }
};

void compute_max(const Model &m, Chart &a, Index p, Index q) {
    if (a.stamp[q] == p) return;
    a.stamp[q] = p;
    double best = missing;
    Index winner = 0;
    const double *row = m.log_trans + q * m.contexts;
    const double *base = a.score.data() + p * m.contexts;
    const Index first=m.range_begin[q], end=m.range_begin[q+1];
    const Index count=first==end ? m.contexts : end-first;
    for (Index j = 0; j < count; ++j) {
        const Index h = first==end ? j : m.indices[first+j];
        double s = base[h] + row[h];
        if (s > best) {
            best = s;
            winner = h;
        }
    }
    a.maximum[q] = best;
    a.source[q] = winner;
}

void advance(const Model &m, Chart &a, Index p, Index width) {
    const Index n = m.contexts;
    if (std::isfinite(m.escape[p])) {
        for (Index h = 0; h < n; ++h)
            a.relax((p+1)*n+h, a.score[p*n+h]+m.escape[p], {h,1,-1,-1});
    }
    for (Index w = 1; w <= width; ++w) {
        Index c = m.code[(p+w)*(m.width+1)+w];
        if (c < 0 || !std::isfinite(m.null_emit[c])) continue;
        for (Index h = 0; h < n; ++h) {
            double val = a.score[p*n+h] + m.log_null[h] + m.null_emit[c];
            a.relax((p+w)*n+h, val, {h,w,m.null_unit,c});
        }
    }
    for (Index w = 1; w <= width; ++w) {
        Index c = m.code[(p+w)*(m.width+1)+w];
        if (c < 0) continue;
        for (Index j = m.slot_start[c]; j < m.slot_start[c+1]; ++j) {
            Index q = m.slot_ids[j];
            compute_max(m,a,p,q);
            a.relax((p+w)*n+m.dst[q],a.maximum[q]+m.log_out[j],{a.source[q],w,m.unit[q],c});
        }
    }
}
} // namespace

extern "C" double decode(const Model *model, Index length, Link *out, Index *dest) {
    const Model &m = *model;
    Chart a((length+1)*m.contexts, m.slots);
    a.score[0] = 0;
    for (Index p=0; p<length; ++p) advance(m,a,p,std::min(length-p,m.width));
    const auto start = a.score.begin()+length*m.contexts;
    Index h = std::max_element(start,a.score.end()) - start;
    double score = start[h];
    if (!std::isfinite(score)) return score;
    for (Index p=length; p>0;) {
        Link l = a.step[p*m.contexts+h];
        out[p] = l;
        dest[p] = h;
        p -= l.width;
        h = l.prev;
    }
    return score;
}

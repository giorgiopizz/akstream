// Histograms as ROOT streams them: TH1D, TH2D, TH3D (TH1 v8, TH2 v5, TH3 v6, TAxis v10) and THnD (THnT<double> v1,
// THn, THnBase, TNDArrayT<double> v2), from bin contents with under- and overflow, optional sums of squared weights
// (fSumw2) and bin edges (regular: fXmin, fXmax; variable: fXbins) or labels.
//
// The statistics are what ROOT computes from the bins (TH1::ResetStats -> GetStats, PutStats): over the in-range bins
// at their centres (TAxis::GetBinCenter), err = sqrt(sumw2) (sqrt(|w|) without fSumw2) entering as err * err, summed in
// ROOT's loop order (z outer, x inner), so that the file holds the same bits as a histogram ROOT filled with
// SetBinContent / SetBinError and then ResetStats(); fEntries, unless given, is ResetStats's: over every cell (flow
// included) the effective number of entries (sum w)^2 / sum err^2 with fSumw2, sum w without. THnD has no ResetStats: its sums are the same ones
// over the in-range bins in its storage order, fTsumw2 = -1 without errors (as THnBase).
#pragma once

#include <cmath>

#include "rootio.h"

namespace rootio {

struct HAxis {
    std::string name, title;
    i32 nbins = 1;
    double xmin = 0, xmax = 1;
    std::vector<double> edges;         // nbins + 1 variable edges, or empty (regular)
    std::vector<std::string> labels;   // one per bin, or empty

    // TAxis::GetBinCenter
    double center(i32 bin) const {
        if (edges.empty() || bin < 1 || bin > nbins) {
            double width = (xmax - xmin) / double(nbins);
            return xmin + (bin - 0.5) * width;
        }
        double width = edges[bin] - edges[bin - 1];
        return edges[bin - 1] + 0.5 * width;
    }
};

template <class... A>
[[noreturn]] void bad(A &&...a) {
    throw UsageError(cat(std::forward<A>(a)...));
}

struct HistSpec {
    std::string name, title;
    std::vector<HAxis> axes;
    // with under- and overflow; TH: x fastest (ROOT's global bin = x + (nx + 2) * (y + (ny + 2) * z));
    // THn: the last axis fastest (TNDArray)
    std::vector<double> values;
    std::vector<double> sumw2;  // the same layout, or empty: no fSumw2
    std::optional<double> entries;
    bool thn = false;  // THnD (any number of axes) instead of TH1D / TH2D / TH3D

    std::string cls() const {
        if (thn) return "THnT<double>";
        return axes.size() == 1 ? "TH1D" : axes.size() == 2 ? "TH2D" : "TH3D";
    }

    void check() const {
        if (axes.empty() || (!thn && axes.size() > 3)) bad(name, ": TH1D / TH2D / TH3D have 1-3 axes (", axes.size(), " given)");
        size_t cells = 1;
        for (auto &a : axes) {
            if (a.nbins < 1) bad(name, ": an axis without bins");
            if (!a.edges.empty()) {
                if (a.edges.size() != size_t(a.nbins) + 1) bad(name, ": ", a.edges.size(), " edges for ", a.nbins, " bins");
                for (size_t i = 1; i < a.edges.size(); ++i)
                    if (!(a.edges[i] > a.edges[i - 1])) bad(name, ": bin edges must increase");
            } else if (!(a.xmax > a.xmin)) {
                bad(name, ": an axis with xmax <= xmin");
            }
            if (!a.labels.empty() && a.labels.size() != size_t(a.nbins)) bad(name, ": ", a.labels.size(), " labels for ", a.nbins, " bins");
            cells *= size_t(a.nbins) + 2;
        }
        if (values.size() != cells) bad(name, ": ", values.size(), " bin contents, ", cells, " cells with under- and overflow");
        if (!sumw2.empty() && sumw2.size() != cells) bad(name, ": ", sumw2.size(), " sums of squared weights for ", cells, " cells");
    }
};

// ---------------------------------------------------------------- streaming helpers
// object / class references: byte offsets counted from the key start (origin = the key length)
struct HW : W {
    size_t origin;
    std::unordered_map<std::string, u32> classes;  // class name -> its reference tag
    explicit HW(size_t o) : origin(o) {}

    // WriteObjectAny for an object of `cls` streamed by body(): a new class tag the first time, a reference after
    template <class F>
    void object_any(const std::string &cls, F &&body) {
        size_t p = begin();
        auto it = classes.find(cls);
        if (it == classes.end()) {
            classes[cls] = u32(origin + b.size() + kMapOffset) | kClassMask;
            u32_(kNewClassTag);
            cstring(cls);
        } else {
            u32_(it->second);
        }
        body();
        end(p);
    }
    void tarrayd(const std::vector<double> &v) {  // TArrayD::Streamer: fN, then the values (no version)
        i32_(i32(v.size()));
        for (double x : v) f64_(x);
    }
    void f32_(float v) { be(v); }
    void tobject_(u32 unique, u32 bits) {
        u16_(1);
        u32_(unique);
        u32_(bits);
    }
    void named(const std::string &name, const std::string &title, u32 bits) {
        size_t p = begin();
        u16_(1);
        tobject_(0, bits);
        tstring(name);
        tstring(title);
        end(p);
    }
};

constexpr u32 kObjBits = 0;           // the members' TObject bits, as ROOT writes them
constexpr u32 kHistBits = 0x00000008;  // kMustCleanup (a histogram registered in a directory), as ROOT writes it

// the axis attributes ROOT 6.40 gives: a TH's x / y / z axis (gStyle "Modern"; the y title offset 0: automatic), or a
// THn's (its TAxis made without the style: TAttAxis's own defaults)
enum class AxisStyle { X, Y, Z, THn };

// TAxis v10 (TNamed, TAttAxis v4, ...)
inline void write_axis(HW &w, const HAxis &a, AxisStyle style) {
    size_t p = w.begin();
    w.u16_(10);
    w.named(a.name, a.title, kObjBits);
    {
        size_t q = w.begin();
        w.u16_(4);
        bool th = style != AxisStyle::THn;
        w.i32_(th ? 510 : 0);         // fNdivisions
        w.i16_(th ? 1 : 0);           // fAxisColor
        w.i16_(th ? 1 : 0);           // fLabelColor
        w.i16_(th ? 42 : 0);          // fLabelFont
        w.f32_(th ? 0.005f : 0.0f);   // fLabelOffset
        w.f32_(th ? 0.035f : 0.0f);   // fLabelSize
        w.f32_(th ? 0.03f : 0.0f);    // fTickLength
        w.f32_(style == AxisStyle::X || style == AxisStyle::Z ? 1.0f : 0.0f);  // fTitleOffset
        w.f32_(th ? 0.035f : 0.05f);  // fTitleSize
        w.i16_(1);                    // fTitleColor
        w.i16_(42);                   // fTitleFont
        w.end(q);
    }
    w.i32_(a.nbins);
    w.f64_(a.edges.empty() ? a.xmin : a.edges.front());
    w.f64_(a.edges.empty() ? a.xmax : a.edges.back());
    w.tarrayd(a.edges);
    w.i32_(0);  // fFirst
    w.i32_(0);  // fLast
    // fBits2: labels on every bin make the axis alphanumeric and extendable (TAxis::SetBinLabel)
    w.u16_(a.labels.empty() ? 0 : 0x0003);
    w.u8_(0);       // fTimeDisplay
    w.tstring("");  // fTimeFormat
    if (a.labels.empty()) {
        w.u32_(0);  // fLabels
    } else {
        w.object_any("THashList", [&] {  // TList::Streamer
            size_t q = w.begin();
            w.u16_(5);
            w.tobject_(0, kObjBits);
            w.tstring("");
            w.i32_(i32(a.labels.size()));
            for (size_t i = 0; i < a.labels.size(); ++i) {
                w.object_any("TObjString", [&] {
                    size_t r = w.begin();
                    w.u16_(1);
                    w.tobject_(u32(i + 1), kObjBits);  // fUniqueID: the bin
                    w.tstring(a.labels[i]);
                    w.end(r);
                });
                w.u8_(0);  // the link's option string
            }
            w.end(q);
        });
    }
    w.u32_(0);  // fModLabs
    w.end(p);
}

// ROOT's statistics of a TH (TH1::GetStats over the in-range bins, as after ResetStats)
inline std::vector<double> th_stats(const HistSpec &h) {
    size_t nd = h.axes.size();
    std::vector<double> st(nd == 1 ? 4 : nd == 2 ? 7 : 11, 0.0);
    const HAxis &X = h.axes[0];
    const HAxis *Y = nd > 1 ? &h.axes[1] : nullptr;
    const HAxis *Z = nd > 2 ? &h.axes[2] : nullptr;
    // x / y / z statistics make no sense on an extendable labelled axis (TH1::GetStats's labelHist)
    bool lx = !X.labels.empty(), ly = Y && !Y->labels.empty(), lz = Z && !Z->labels.empty();
    i32 nx = X.nbins, ny = Y ? Y->nbins : 1, nz = Z ? Z->nbins : 1;
    i32 y0 = Y ? 1 : 0, z0 = Z ? 1 : 0;
    i32 y1 = Y ? ny : 0, z1 = Z ? nz : 0;
    for (i32 bz = z0; bz <= z1; ++bz) {
        double z = Z ? Z->center(bz) : 0;
        for (i32 by = y0; by <= y1; ++by) {
            double y = Y ? Y->center(by) : 0;
            for (i32 bx = 1; bx <= nx; ++bx) {
                size_t bin = size_t(bx) + size_t(nx + 2) * (size_t(by) + size_t(ny + 2) * size_t(bz));
                double x = X.center(bx);
                double w = h.values[bin];
                double err = std::fabs(h.sumw2.empty() ? std::sqrt(std::fabs(w)) : std::sqrt(h.sumw2[bin]));
                st[0] += w;
                st[1] += err * err;
                if (!lx) {
                    st[2] += w * x;
                    st[3] += w * x * x;
                }
                if (Y && !ly) {
                    st[4] += w * y;
                    st[5] += w * y * y;
                }
                if (Y && !lx && !ly) st[6] += w * x * y;
                if (Z) {
                    if (!lz) {
                        st[7] += w * z;
                        st[8] += w * z * z;
                    }
                    if (!lx && !lz) st[9] += w * x * z;
                    if (!ly && !lz) st[10] += w * y * z;
                }
            }
        }
    }
    return st;
}

// fEntries as ROOT 6.40's TH1::ResetStats sets it: from every cell, under- and overflow included (summed in bin
// order, err * err as in GetStats): sum w (signed), or the effective entries (sum w)^2 / sum err^2 with fSumw2
inline double default_entries(const HistSpec &h) {
    double sumw = 0, sumerr2 = 0;
    for (size_t b = 0; b < h.values.size(); ++b) {
        double w = h.values[b];
        double err = std::fabs(h.sumw2.empty() ? std::sqrt(std::fabs(w)) : std::sqrt(h.sumw2[b]));
        sumw += w;
        sumerr2 += err * err;
    }
    return !h.sumw2.empty() && sumerr2 > 0 ? sumw * sumw / sumerr2 : sumw;
}

// the streamed TH1D / TH2D / TH3D
inline std::vector<u8> serialize_th(const HistSpec &h, size_t origin) {
    h.check();
    size_t nd = h.axes.size();
    std::vector<double> st = th_stats(h);
    double entries = h.entries ? *h.entries : default_entries(h);
    HAxis dflt[3];
    for (int i = 0; i < 3; ++i) dflt[i].name = i == 0 ? "xaxis" : i == 1 ? "yaxis" : "zaxis";
    std::vector<HAxis> axes(3);
    for (size_t i = 0; i < 3; ++i) {
        axes[i] = i < nd ? h.axes[i] : dflt[i];
        if (i < nd && axes[i].name.empty()) axes[i].name = dflt[i].name;
    }
    HW w(origin);
    size_t p_top = w.begin();
    w.u16_(nd == 1 ? 3 : 4);  // TH1D v3, TH2D v4, TH3D v4
    size_t p_mid = 0;
    if (nd > 1) {
        p_mid = w.begin();
        w.u16_(nd == 2 ? 5 : 6);  // TH2 v5, TH3 v6
    }
    size_t p_th1 = w.begin();
    w.u16_(8);  // TH1 v8
    w.named(h.name, h.title, kHistBits);
    w.raw_n("@\x00\x00\x08\x00\x02\x02Z\x00\x01\x00\x01", 12);          // TAttLine: 602, 1, 1
    w.raw_n("@\x00\x00\x06\x00\x02\x00\x00\x03\xe9", 10);              // TAttFill: 0, 1001
    w.raw_n("@\x00\x00\n\x00\x03\x00\x01\x00\x01?\x80\x00\x00", 14);  // TAttMarker v3: 1, 1, 1.0
    w.i32_(i32(h.values.size()));  // fNcells
    write_axis(w, axes[0], AxisStyle::X);
    write_axis(w, axes[1], AxisStyle::Y);
    write_axis(w, axes[2], AxisStyle::Z);
    w.i16_(0);     // fBarOffset
    w.i16_(1000);  // fBarWidth
    w.f64_(entries);
    w.f64_(st[0]);  // fTsumw
    w.f64_(st[1]);  // fTsumw2
    w.f64_(st[2]);  // fTsumwx
    w.f64_(st[3]);  // fTsumwx2
    w.f64_(-1111);  // fMaximum
    w.f64_(-1111);  // fMinimum
    w.f64_(0);      // fNormFactor
    w.tarrayd({});  // fContour
    w.tarrayd(h.sumw2);
    w.tstring("");  // fOption
    {               // fFunctions: an empty TList (owner of its functions: ROOT's bits 0x14000)
        size_t q = w.begin();
        w.u16_(5);
        w.tobject_(0, 0x00014000);
        w.tstring("");
        w.i32_(0);
        w.end(q);
    }
    w.i32_(0);  // fBufferSize
    w.u8_(0);   // fBuffer (none)
    w.i32_(0);  // fBinStatErrOpt: kNormal
    w.i32_(2);  // fStatOverflows: kNeutral
    w.end(p_th1);
    if (nd == 2) {
        w.f64_(1.0);    // fScalefactor
        w.f64_(st[4]);  // fTsumwy
        w.f64_(st[5]);  // fTsumwy2
        w.f64_(st[6]);  // fTsumwxy
    } else if (nd == 3) {
        w.raw_n("@\x00\x00\x02\x00\x01", 6);  // TAtt3D v1 (no members)
        for (int k = 4; k < 11; ++k) w.f64_(st[k]);  // fTsumwy, y2, xy, z, z2, xz, yz
    }
    if (nd > 1) w.end(p_mid);
    w.tarrayd(h.values);  // TArrayD: the bin contents
    w.end(p_top);
    return std::move(w.b);
}

// the streamed THnT<double>
inline std::vector<u8> serialize_thn(const HistSpec &h, size_t origin) {
    h.check();
    size_t nd = h.axes.size();
    // the sums over the in-range bins, in storage order (the last axis fastest)
    double sumw = 0, sumw2 = 0;
    std::vector<double> sx(nd, 0.0), sx2(nd, 0.0);
    std::vector<i32> idx(nd, 0);
    for (size_t bin = 0; bin < h.values.size(); ++bin) {
        size_t rest = bin;
        bool inside = true;
        for (size_t d = nd; d-- > 0;) {
            i32 n2 = h.axes[d].nbins + 2;
            idx[d] = i32(rest % size_t(n2));
            rest /= size_t(n2);
            inside = inside && idx[d] >= 1 && idx[d] <= h.axes[d].nbins;
        }
        if (!inside || h.sumw2.empty()) continue;  // without errors THnBase keeps no sums (fTsumw2 = -1)
        double w = h.values[bin];
        sumw += w;
        if (!h.sumw2.empty()) sumw2 += h.sumw2[bin];
        for (size_t d = 0; d < nd; ++d) {
            double x = h.axes[d].center(idx[d]);
            sx[d] += w * x;
            sx2[d] += w * x * x;
        }
    }
    double entries = h.entries ? *h.entries : default_entries(h);
    std::vector<i64> sizes(nd + 1);  // TNDArray::Init: sizes[d] = cells of the axes d.. (sizes[nd] = 1)
    sizes[nd] = 1;
    for (size_t i = 0; i < nd; ++i) sizes[nd - i - 1] = sizes[nd - i] * (h.axes[nd - i - 1].nbins + 2);
    HW w(origin);
    auto ndarray = [&](const std::vector<double> &data) {  // TNDArrayT<double> v2
        size_t p = w.begin();
        w.u16_(2);
        {
            size_t q = w.begin();  // TNDArray v2
            w.u16_(2);
            w.tobject_(0, kObjBits);
            size_t r = w.begin();  // fSizes: vector<Long64_t> (ROOT writes its collection version 10)
            w.u16_(10);
            w.i32_(i32(sizes.size()));  // the sizes also when the data is not allocated (fSumw2 without errors)
            for (i64 v : sizes) w.i64_(v);
            w.end(r);
            w.end(q);
        }
        size_t r = w.begin();  // fData: vector<double>
        w.u16_(10);
        w.i32_(i32(data.size()));
        for (double v : data) w.f64_(v);
        w.end(r);
        w.end(p);
    };
    size_t p_t = w.begin();
    w.u16_(1);  // THnT<double> v1
    size_t p_n = w.begin();
    w.u16_(1);  // THn v1
    size_t p_b = w.begin();
    w.u16_(1);  // THnBase v1
    w.named(h.name, h.title, kObjBits);
    w.i32_(i32(nd));
    {  // fAxes: TObjArray of TAxis, owning them (kIsOwner)
        size_t q = w.begin();
        w.u16_(3);
        w.tobject_(0, 0x00004000);
        w.tstring("");
        w.i32_(i32(nd));
        w.i32_(0);  // fLowerBound
        for (size_t d = 0; d < nd; ++d) {
            HAxis a = h.axes[d];
            if (a.name.empty()) a.name = cat("axis", d);
            w.object_any("TAxis", [&] { write_axis(w, a, AxisStyle::THn); });  // count, class tag, then TAxis's own count + version
        }
        w.end(q);
    }
    w.f64_(entries);
    w.f64_(sumw);
    w.f64_(h.sumw2.empty() ? -1.0 : sumw2);
    w.tarrayd(sx);
    w.tarrayd(sx2);
    w.end(p_b);
    ndarray(h.sumw2);  // fSumw2
    w.end(p_n);
    ndarray(h.values);  // fArray
    w.end(p_t);
    return std::move(w.b);
}

inline std::vector<u8> serialize_hist(const HistSpec &h, size_t origin) {
    return h.thn ? serialize_thn(h, origin) : serialize_th(h, origin);
}

// ---------------------------------------------------------------- reading
// TH1 / TH2 / TH3 of any content type (TH1D / F / I / S / C / L: their TArray base), THnT<T>; the members needed for the
// bins (axes, contents, fSumw2) and the statistics are decoded, the others skipped through their byte counts.
// Profiles (TProfile*) and THnSparse are refused.
struct ReadHist {
    HistSpec spec;
    std::string cls;
    double tsumw = 0, tsumw2 = 0;
    std::vector<double> tsumwx, tsumwx2;  // per axis (TH: x, y, z)
};

// the element type of a TH*X / THnT<X> class: 'D' 'F' 'I' 'S' 'C' 'L'
inline char content_type(const std::string &cls) {
    if (cls.rfind("THnT<", 0) == 0) {
        std::string t = cls.substr(5, cls.size() - 6);
        if (t == "double") return 'D';
        if (t == "float") return 'F';
        if (t == "int") return 'I';
        if (t == "short") return 'S';
        if (t == "char") return 'C';
        if (t == "long" || t == "Long64_t" || t == "long long") return 'L';
        bad(cls, ": unsupported THn content type");
    }
    if (cls.size() == 4 && cls.compare(0, 2, "TH") == 0 && cls[2] >= '1' && cls[2] <= '3') {
        char t = cls[3];
        if (t == 'D' || t == 'F' || t == 'I' || t == 'S' || t == 'C' || t == 'L') return t;
    }
    bad(cls, ": not a TH1 / TH2 / TH3 / THnT histogram (profiles and THnSparse are not supported)");
}

inline double read_number(Cursor &c, char t) {
    switch (t) {
        case 'D': return c.be<double>();
        case 'F': return c.be<float>();
        case 'I': return c.be<i32>();
        case 'S': return c.be<i16>();
        case 'C': return c.be<std::int8_t>();
        default: return double(c.be<i64>());
    }
}

inline std::vector<double> read_tarray(Cursor &c, char t) {  // TArrayX::Streamer: fN, then the values
    i32 n = c.i32_();
    if (n < 0) fail("corrupt TArray (", n, " values)");
    std::vector<double> v(static_cast<size_t>(n));
    for (auto &x : v) x = read_number(c, t);
    return v;
}

// WriteObjectAny: null, or a byte count, a class tag (new or a reference) and the object; f(cursor) reads the object.
// Returns false for a null pointer.
template <class F>
bool read_object_any(Cursor &c, F &&f) {
    u32 first = c.u32_();
    if (first == 0) return false;
    if (!(first & kByteCountMask)) fail("an object without a byte count");
    size_t end = c.pos + (first & ~kByteCountMask);
    u32 tag = c.u32_();
    if (tag == kNewClassTag) c.cstring();
    else if (!(tag & kClassMask)) fail("an object reference where an object was expected");
    f(c);
    c.seek(end);
    return true;
}

inline HAxis read_axis(Cursor &c) {
    Header h = c.header();
    if (h.version < 6) fail("TAxis version ", h.version, " is not supported");
    HAxis a;
    auto [name, title] = c.tnamed();
    a.name = name, a.title = title;
    c.skip_object();  // TAttAxis
    a.nbins = c.i32_();
    a.xmin = c.be<double>();
    a.xmax = c.be<double>();
    a.edges = read_tarray(c, 'D');
    c.i32_();  // fFirst
    c.i32_();  // fLast
    if (h.version >= 9) c.u16_();  // fBits2
    c.u8_();                       // fTimeDisplay
    c.string();                    // fTimeFormat
    std::vector<std::pair<u32, std::string>> labels;
    read_object_any(c, [&](Cursor &k) {  // fLabels: a THashList of TObjString, fUniqueID = the bin
        Header l = k.header();
        k.tobject();
        k.string();
        i32 n = k.i32_();
        for (i32 i = 0; i < n; ++i) {
            read_object_any(k, [&](Cursor &o) {
                Header s = o.header();
                u32 bin = o.tobject();
                labels.push_back({bin, o.string()});
                o.finish(s);
            });
            u8 nch = k.u8_();  // the link's option
            k.skip(nch);
        }
        k.finish(l);
    });
    c.finish(h);  // fModLabs and the rest
    if (!labels.empty()) {
        // a label on every bin: a category axis; fewer: kept as names of the bins that have one
        a.labels.assign(size_t(a.nbins), std::string());
        for (auto &[bin, s] : labels)
            if (bin >= 1 && bin <= u32(a.nbins)) a.labels[bin - 1] = s;
    }
    if (a.edges.size() != size_t(a.nbins) + 1) a.edges.clear();
    return a;
}

inline ReadHist read_th(const std::vector<u8> &buf, size_t keylen, const std::string &cls) {
    char t = content_type(cls);
    size_t nd = size_t(cls[2] - '0');
    ReadHist r;
    r.cls = cls;
    Cursor c(buf.data(), buf.size(), keylen);
    Header top = c.header();
    Header mid{};
    if (nd > 1) mid = c.header();  // TH2 / TH3
    Header th1 = c.header();
    if (th1.version < 5) fail(cls, ": TH1 version ", th1.version, " is not supported");
    auto [name, title] = c.tnamed();
    r.spec.name = name, r.spec.title = title;
    c.skip_object();  // TAttLine
    c.skip_object();  // TAttFill
    c.skip_object();  // TAttMarker
    i32 ncells = c.i32_();
    HAxis axes[3] = {read_axis(c), read_axis(c), read_axis(c)};
    c.i16_();  // fBarOffset
    c.i16_();  // fBarWidth
    r.spec.entries = c.be<double>();
    r.tsumw = c.be<double>();
    r.tsumw2 = c.be<double>();
    r.tsumwx = {c.be<double>()};
    r.tsumwx2 = {c.be<double>()};
    c.skip(3 * 8);           // fMaximum, fMinimum, fNormFactor
    read_tarray(c, 'D');     // fContour
    r.spec.sumw2 = read_tarray(c, 'D');
    c.finish(th1);  // fOption, fFunctions, fBuffer, ...
    if (nd == 2) {
        c.be<double>();  // fScalefactor
        r.tsumwx.push_back(c.be<double>());  // fTsumwy
        r.tsumwx2.push_back(c.be<double>());  // fTsumwy2
        c.finish(mid);
    } else if (nd == 3) {
        c.skip_object();  // TAtt3D
        r.tsumwx.push_back(c.be<double>());   // fTsumwy
        r.tsumwx2.push_back(c.be<double>());  // fTsumwy2
        c.be<double>();                       // fTsumwxy
        r.tsumwx.push_back(c.be<double>());   // fTsumwz
        r.tsumwx2.push_back(c.be<double>());  // fTsumwz2
        c.finish(mid);
    }
    r.spec.values = read_tarray(c, t);  // the TArrayX base: the bin contents
    c.finish(top);
    for (size_t i = 0; i < nd; ++i) r.spec.axes.push_back(axes[i]);
    size_t cells = 1;
    for (auto &a : r.spec.axes) cells *= size_t(a.nbins) + 2;
    if (r.spec.values.size() != cells || size_t(ncells) != cells)
        fail(cls, " ", name, ": ", r.spec.values.size(), " bin contents for ", cells, " cells");
    if (!r.spec.sumw2.empty() && r.spec.sumw2.size() != cells)
        fail(cls, " ", name, ": ", r.spec.sumw2.size(), " sums of squared weights for ", cells, " cells");
    return r;
}

inline ReadHist read_thn(const std::vector<u8> &buf, size_t keylen, const std::string &cls) {
    char t = content_type(cls);
    ReadHist r;
    r.cls = cls;
    r.spec.thn = true;
    Cursor c(buf.data(), buf.size(), keylen);
    Header ht = c.header();  // THnT<T>
    Header hn = c.header();  // THn
    Header hb = c.header();  // THnBase
    auto [name, title] = c.tnamed();
    r.spec.name = name, r.spec.title = title;
    i32 nd = c.i32_();
    {  // fAxes
        Header a = c.header();
        c.tobject();
        c.string();
        i32 n = c.i32_();
        c.i32_();  // fLowerBound
        for (i32 i = 0; i < n; ++i)
            if (!read_object_any(c, [&](Cursor &k) { r.spec.axes.push_back(read_axis(k)); }))
                fail(cls, " ", name, ": a missing axis");
        c.finish(a);
    }
    if (i32(r.spec.axes.size()) != nd) fail(cls, " ", name, ": ", r.spec.axes.size(), " axes for ", nd, " dimensions");
    r.spec.entries = c.be<double>();
    r.tsumw = c.be<double>();
    r.tsumw2 = c.be<double>();
    r.tsumwx = read_tarray(c, 'D');
    r.tsumwx2 = read_tarray(c, 'D');
    c.finish(hb);
    auto ndarray = [&](char type) {  // TNDArrayT<T>: TNDArray (TObject, fSizes), fData
        Header p = c.header();
        Header q = c.header();
        c.tobject();
        Header s = c.header();  // vector<Long64_t>
        c.finish(s);
        c.finish(q);
        Header d = c.header();  // vector<T>
        i32 n = c.i32_();
        if (n < 0) fail("corrupt THn data");
        std::vector<double> v(static_cast<size_t>(n));
        for (auto &x : v) x = read_number(c, type);
        c.finish(d);
        c.finish(p);
        return v;
    };
    r.spec.sumw2 = ndarray('D');
    c.finish(hn);
    r.spec.values = ndarray(t);
    c.finish(ht);
    size_t cells = 1;
    for (auto &a : r.spec.axes) cells *= size_t(a.nbins) + 2;
    if (r.spec.values.empty()) r.spec.values.assign(cells, 0.0);  // never filled: not allocated
    if (r.spec.values.size() != cells) fail(cls, " ", name, ": ", r.spec.values.size(), " bin contents for ", cells, " cells");
    if (!r.spec.sumw2.empty() && r.spec.sumw2.size() != cells)
        fail(cls, " ", name, ": ", r.spec.sumw2.size(), " sums of squared weights for ", cells, " cells");
    return r;
}

inline ReadHist read_hist(const std::vector<u8> &buf, size_t keylen, const std::string &cls) {
    return cls.rfind("THnT<", 0) == 0 ? read_thn(buf, keylen, cls) : read_th(buf, keylen, cls);
}

}  // namespace rootio

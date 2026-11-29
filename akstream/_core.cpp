// akstream._core: the C++ part of akstream, one extension with a submodule per piece (the sources in akstream/cpp/):
//
//     akstream._core.hep    4-vector and jagged kernels
//     akstream._core.exec   the fused-block interpreter (numpy's ufunc inner loops)
//     akstream._core.rows   row sets and comparisons with nominal
//     akstream._core.io     ROOT file reading and writing, histograms
//
// root:// is akstream._xrootd, a separate extension (it links the XRootD client, absent on many machines).
#include "cpp/common.h"

NB_MODULE(_core, m) {
    m.doc() = "the C++ part of akstream (hep, exec, rows, io)";
    akstream::init_hep(m.def_submodule("hep"));
    akstream::init_exec(m.def_submodule("exec"));
    akstream::init_rows(m.def_submodule("rows"));
    akstream::init_io(m.def_submodule("io"));
}

// akstream/cpp/common.h: what the modules of akstream._core share (akstream/_core.cpp puts each in a submodule).
#pragma once

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>

#include <cstdint>

namespace nb = nanobind;

namespace akstream {

// int64 arrays: sorted root row ids (rows), list offsets (io)
using Ids = nb::ndarray<const std::int64_t, nb::ndim<1>, nb::c_contig, nb::device::cpu>;
// any read-only C-contiguous numpy array (its dtype read at run time)
using AnyArray = nb::ndarray<nb::ro, nb::c_contig, nb::device::cpu>;

void init_hep(nb::module_ m);   // hep.cpp: 4-vector and jagged kernels (akstream/jagged.py, hep.py, vector.py)
void init_exec(nb::module_ m);  // exec.cpp: the fused-block interpreter (akstream/fuse.py)
void init_rows(nb::module_ m);  // rows.cpp: row sets and comparisons with nominal (akstream/rows.py)
void init_io(nb::module_ m);    // io.cpp: ROOT files and histograms (akstream/root.py)

}  // namespace akstream

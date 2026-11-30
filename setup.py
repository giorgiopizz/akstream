"""the C++ extensions of akstream (the rest of the package is pure Python, configured in pyproject.toml), nanobind:

    akstream._core    one extension, the sources in akstream/cpp/: the 4-vector and jagged kernels (_core.hep), the
                      fused-block interpreter (_core.exec), row sets and comparisons with nominal (_core.rows), ROOT
                      file reading and writing (_core.io; links libdeflate, zstd, liblzma and liblz4)
    akstream._xrootd  root:// files, only where the XRootD client is installed (its headers and libXrdCl):
                      XRD_INC / XRD_LIB point to them, AKSTREAM_NO_XROOTD=1 skips it

Everything is compiled without fused multiply-add and without the sin + cos -> sincos fusion, so that the kernels round
as the numpy formulas they replace (the I/O code does no arithmetic these change). AKSTREAM_STATIC_LIBSTDCXX=1 links libstdc++ statically (for a build used where the
compiler runtime is absent).
"""
import ctypes.util
import os

import nanobind
import numpy
from setuptools import Extension, setup

# AKSTREAM_STATIC_LIBSTDCXX=1: link libstdc++ statically (a build that loads where the compiler's runtime is absent)
EXTRA_LINK = ["-static-libstdc++", "-static-libgcc"] if os.environ.get("AKSTREAM_STATIC_LIBSTDCXX") == "1" else []
# no fused multiply-add, and no sin + cos -> sincos fusion (glibc's sincos rounds differently from sin and cos): the
# kernels must round exactly as the numpy formulas they replace
EXACT = ["-ffp-contract=off", "-fno-fast-math"]
NB = os.path.dirname(nanobind.__file__)


def nanobind_extension(name, sources, link=(), include_dirs=(), flags=()):
    """an extension with nanobind's own library compiled in (nanobind ships it as a source; one copy per extension,
    so that parallel builds do not share its object file)."""
    nb = os.path.join("build", "nanobind", name.split(".")[-1] + "_nb.cpp")
    os.makedirs(os.path.dirname(nb), exist_ok=True)
    text = f'#include "{os.path.join(NB, "src", "nb_combined.cpp")}"\n'
    if not os.path.exists(nb) or open(nb).read() != text:
        with open(nb, "w") as f:
            f.write(text)
    return Extension(
        name, sources=list(sources) + [nb],
        include_dirs=[os.path.join(NB, "include"), os.path.join(NB, "ext", "robin_map", "include"), *include_dirs],
        extra_compile_args=["-std=c++17", "-O2", "-fvisibility=hidden", "-DNDEBUG", *flags],
        extra_link_args=[*link, *EXTRA_LINK], language="c++")


def library(name):
    """the link argument of the shared library `name` (lz4 -> -l:liblz4.so.1: no development symlink needed); also
    looked for in LIBRARY_PATH, which the compiler searches (Homebrew's lib on macOS)."""
    for d in os.environ.get("LIBRARY_PATH", "").split(":"):
        if d and any(os.path.exists(os.path.join(d, f"lib{name}{ext}")) for ext in (".so", ".dylib")):
            return f"-l{name}"
    found = ctypes.util.find_library(name)
    if found is None:
        raise SystemExit(f"akstream._core needs lib{name} and its headers (the ROOT compression codecs: libdeflate, "
                         f"zstd, liblzma, liblz4)")
    return found if os.path.isabs(found) else f"-l:{found}"


def xrootd():
    """(include dir, lib dir) of the XRootD client, or None."""
    if os.environ.get("AKSTREAM_NO_XROOTD") == "1":
        return None
    dirs = [os.environ.get("XRD_INC")] + [p for v in ("CPLUS_INCLUDE_PATH", "CPATH") for p in
                                          os.environ.get(v, "").split(":")] + ["/usr/include", "/usr/local/include"]
    inc = next((os.path.join(d, "xrootd") for d in dirs if d and
                os.path.exists(os.path.join(d, "xrootd", "XrdCl", "XrdClFile.hh"))), None)
    libs = [os.environ.get("XRD_LIB")] + os.environ.get("LD_LIBRARY_PATH", "").split(":") + ["/usr/lib64", "/usr/lib"]
    lib = next((d for d in libs if d and os.path.exists(os.path.join(d, "libXrdCl.so"))), None)
    return (inc, lib) if inc and lib else None


def streamer_include():
    """akstream/cpp/streamerinfo.inc: the StreamerInfo record (streamerinfo.bin, made by tools/gen_streamers.py with
    ROOT) as a C array, for rootio.h (build.sh writes it too)."""
    b = open("akstream/cpp/streamerinfo.bin", "rb").read()
    rows = [", ".join(str(x) for x in b[i:i + 24]) for i in range(0, len(b), 24)]
    text = "// generated from streamerinfo.bin by setup.py / build.sh\n" + ",\n".join(rows) + "\n"
    path = "akstream/cpp/streamerinfo.inc"
    if not os.path.exists(path) or open(path).read() != text:
        with open(path, "w") as f:
            f.write(text)


streamer_include()
CORE = ["akstream/_core.cpp"] + [f"akstream/cpp/{m}.cpp" for m in ("hep", "exec", "rows", "io")]
extensions = [
    nanobind_extension("akstream._core", CORE, include_dirs=[numpy.get_include()],
                       flags=EXACT + ["-fno-builtin-sin", "-fno-builtin-cos", "-fno-builtin-sincos"],
                       link=[library(n) for n in ("deflate", "zstd", "lzma", "lz4")] + ["-lpthread"]),
]
xrd = xrootd()
if xrd is not None:
    inc, lib = xrd
    extensions.append(nanobind_extension("akstream._xrootd", ["akstream/_xrootd.cpp"], include_dirs=[inc],
                                         link=[f"-L{lib}", "-lXrdCl", f"-Wl,-rpath,{lib}", "-lpthread"]))

setup(ext_modules=extensions)

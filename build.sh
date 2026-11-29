#!/bin/bash
# in-place build of akstream._core (and akstream._xrootd where the XRootD client is found) with the compiler and Python
# of the current environment, the flags of setup.py: no fused multiply-add, no fast math, no builtin sin / cos / sincos
# (the kernels round as the numpy formulas they replace). Each source is compiled in parallel; nanobind's own library
# once per Python. Codecs: the system's libdeflate, zstd, liblzma and liblz4.
set -e
cd "$(dirname "$0")"
NB=$(python -c "import nanobind, os; print(os.path.dirname(nanobind.__file__))")
NP=$(python -c "import numpy; print(numpy.get_include())")
EXT=$(python -c "import sysconfig; print(sysconfig.get_config_var('EXT_SUFFIX'))")
PYINC=$(python -c "import sysconfig; print(sysconfig.get_paths()['include'])")
O=build/core; mkdir -p $O
[ -f $O/nb_combined$EXT.o ] || g++ -O2 -std=c++17 -fPIC -fvisibility=hidden -DNDEBUG -I$NB/include \
  -I$NB/ext/robin_map/include -I$PYINC -c $NB/src/nb_combined.cpp -o $O/nb_combined$EXT.o
# the streamer records written into every output file, as a C array (tools/gen_streamers.py makes the .bin)
python - <<'EOF'
b = open("akstream/cpp/streamerinfo.bin", "rb").read()
rows = [", ".join(str(x) for x in b[i:i + 24]) for i in range(0, len(b), 24)]
text = "// generated from streamerinfo.bin by setup.py / build.sh\n" + ",\n".join(rows) + "\n"
try:
    old = open("akstream/cpp/streamerinfo.inc").read()
except OSError:
    old = None
if old != text:
    open("akstream/cpp/streamerinfo.inc", "w").write(text)
EOF
FLAGS="-O2 -std=c++17 -fPIC -fvisibility=hidden -DNDEBUG -Wall -Wno-unused-function -ffp-contract=off -fno-fast-math
       -fno-builtin-sin -fno-builtin-cos -fno-builtin-sincos -I$NB/include -I$NP -I$PYINC -Iakstream"
pids=()
for src in akstream/_core.cpp akstream/cpp/hep.cpp akstream/cpp/exec.cpp akstream/cpp/rows.cpp akstream/cpp/io.cpp; do
  g++ $FLAGS -c $src -o $O/$(basename $src .cpp)$EXT.o & pids+=($!)
done
for p in "${pids[@]}"; do wait $p; done
g++ -shared $O/_core$EXT.o $O/hep$EXT.o $O/exec$EXT.o $O/rows$EXT.o $O/io$EXT.o $O/nb_combined$EXT.o \
  -ldeflate -lzstd -llzma -l:liblz4.so.1 -lpthread -o akstream/_core$EXT
echo built akstream/_core$EXT
# root:// through the XRootD client, a separate extension so that akstream._core never needs it
XRD_INC=${XRD_INC:-$(for d in ${CPLUS_INCLUDE_PATH//:/ } /usr/include; do [ -f $d/xrootd/XrdCl/XrdClFile.hh ] && { echo $d/xrootd; break; }; done)}
XRD_LIB=${XRD_LIB:-$(for d in ${LD_LIBRARY_PATH//:/ } /usr/lib64; do ls $d/libXrdCl.so >/dev/null 2>&1 && { echo $d; break; }; done)}
if [ -n "$XRD_INC" ] && [ -n "$XRD_LIB" ]; then
  g++ -O2 -std=c++17 -fPIC -fvisibility=hidden -DNDEBUG -Wall -I$NB/include -I$PYINC -I$XRD_INC -Iakstream \
    -c akstream/_xrootd.cpp -o $O/_xrootd$EXT.o
  g++ -shared $O/_xrootd$EXT.o $O/nb_combined$EXT.o -L$XRD_LIB -lXrdCl -Wl,-rpath,$XRD_LIB -lpthread -o akstream/_xrootd$EXT
  echo built akstream/_xrootd$EXT
else
  echo "no XRootD client headers: akstream._xrootd not built (root:// unavailable)"
fi

#!/bin/bash
# Run from a colabfold-metal checkout after its normal build.sh ef2.
# Use a fresh build for each revision. No model files or downloaded inputs are read.
set -euo pipefail
for file in build/ef2-source.cpp build/core-{core,model,host}.o build/{gemm,tensor}-source.o; do
  if [[ ! -f "$file" ]]; then echo "Build ef2 in this checkout first. Missing $file" >&2; exit 2; fi
done
tmp=$(mktemp -d "${TMPDIR:-/tmp}/metal-review.XXXXXXXX")
trap 'rm -rf "$tmp"' EXIT
preview=0
if grep -q "bool writePreview(" core/host.h; then preview=1; fi
cat > "$tmp/check.mm" <<'END_SOURCE'
#include "core.h"
#include "host.h"
#include "json.h"
#include "kernels.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <unistd.h>
extern const char* PORT_SOURCE;
using namespace mt;

static void requireOk(bool ok, const char* label) {
  if (!ok) { std::fprintf(stderr, "FAIL %s\n", label); std::exit(2); }
}
template <class T> static T* put(const std::vector<T>& v) {
  return uploadNew(v.data(), v.size());
}
static double difference(double x, double y) {
  requireOk(std::isfinite(x) && std::isfinite(y), "nonfinite output or reference");
  return std::abs(x - y);
}

// Launch just four independent rows, leaving T as the key count in each row.
static void pool(unsigned T, unsigned C) {
  constexpr unsigned R = 4;
  const bool fused = C == 256, scratch = !fused || T > 1024;
  std::vector<float> z(R*T*C), score(R*T), w(C, 0.f);
  std::vector<double> ref(R*C, 0.);
  w[0] = 1.f;
  for (unsigned i = 0; i < R; ++i) {
    double sum = 0;
    for (unsigned j = 0; j < T; ++j) {
      size_t k = i*T+j;
      score[k] = (int((j*53 + i*7) % 127) - 63) / 16.f;
      double e = std::exp(double(score[k]));
      sum += e;
      for (unsigned c = 0; c < C; ++c) {
        float v = c ? (int((j*37 + c*17 + i*11) % 193) - 96) / 64.f : score[k];
        z[k*C+c] = v;
        ref[i*C+c] += e*v;
      }
    }
    for (unsigned c = 0; c < C; ++c) ref[i*C+c] /= sum;
  }
  float *dz = put(z), *ds = scratch ? allocT<float>(R*T) : nullptr;
  float *dw = fused ? put(w) : nullptr, *out = allocT<float>(R*C);
  double err = 0.;
  for (int rep = 0; rep < 12; ++rep) {
    if (scratch && fused) fill(ds, 0, R*T*sizeof(float));
    if (!fused) upload(ds, score.data(), R*T*sizeof(float));
    run("ef2_row_pool", Grid{R}, 256, RowPoolArgs{dz, ds, out, T, C, dw});
    auto y = download(out, R*C);
    for (size_t k = 0; k < y.size(); ++k) err = std::max(err, difference(y[k], ref[k]));
  }
  std::printf("pool T=%u C=%u x12 max_abs=%.6g\n", T, C, err);
  requireOk(err < 1e-4, "pool");
  release(dz); if (ds) release(ds); if (dw) release(dw); release(out);
}

static void bins(unsigned n) {
  constexpr unsigned C = 4;
  std::vector<float> s(C), table(C*n);
  s[0] = 1.f; table[n-1] = 5.f;
  int zero = 0;
  int* map = uploadNew(&zero, 1);
  float *x = put(s), *w = put(table), *y = allocT<float>(1);
  run("ef2_plddt_atom", Grid{1}, 64, PlddtArgs{x, map, map, w, y, 1, C, n, 0});
  const double tail = std::exp(5.);
  double ref = (0.5*(n-1)*(n-1) + tail*(n-0.5)) / (n*(n-1+tail));
  double err = difference(download(y, 1)[0], ref);
  std::printf("confidence bins=%u abs=%.6g\n", n, err);
  requireOk(err < 1e-5, "bin expectation");
  release(x); release(y); release(w); release(map);
}

static void norm(int off) {
  constexpr int C = 128, R = 3;
  std::vector<half> x(R*C+off);
  std::vector<float> s(C+off), o(C+off);
  for (int j = 0; j < R*C; ++j) x[off+j] = half(((j*7)%47 - 23) / 16.f);
  for (int c = 0; c < C; ++c) { s[off+c] = 1.f + (c%9)*0.03125f; o[off+c] = (c%5)*0.125f; }
  half *dx = put(x), *dy = allocT<half>(R*C+off);
  float *ds = put(s), *dof = put(o);
  layerNorm(dx+off, dy+off, R, C, ds+off, dof+off);
  auto y = download(dy, R*C+off);
  double err = 0;
  for (int r = 0; r < R; ++r) {
    double m = 0, v = 0;
    for (int j = 0; j < C; ++j) m += float(x[off+r*C+j]) / double(C);
    for (int j = 0; j < C; ++j) {
      double d = float(x[off+r*C+j]) - m;
      v += d*d / C;
    }
    for (int c = 0; c < C; ++c) {
      int at = off+r*C+c;
      double ref = (float(x[at]) - m) * s[off+c] / std::sqrt(v + 1e-5) + o[off+c];
      err = std::max(err, difference(float(y[at]), ref));
    }
  }
  std::printf("layernorm C=128 offset=%d max_abs=%.6g\n", off, err);
  requireOk(err < 3e-3, "offset layer norm");
  release(dx); release(dy); release(ds); release(dof);
}

// Same number of weight elements in both calls. Bias count doubles on the second.
static void tri(int K, int C) {
  constexpr int n = 32, P = n*n;
  std::vector<float> bias(4*C), mask(P, 1.f);
  for (int c = 0; c < C; ++c) {
    const int base = (c/8)*32+c%8;
    bias[base] = 1.f + (c%7)*0.125f; bias[base+16] = -bias[base];
  }
  half *x = allocT<half>(P*K), *w = allocT<half>(K*4*C);
  half *a = allocT<half>(P*C), *b = allocT<half>(P*C);
  float *dm = put(mask), *db = put(bias);
  gemmTriGate(x, w, dm, a, b, 0, P, C, P, n, n, db, false, K);
  auto ha = download(a, P*C), hb = download(b, P*C);
  double err = 0;
  for (int c = 0; c < C; ++c) {
    double ref = 0.5 * bias[(c/8)*32+c%8];
    for (int p = 0; p < P; ++p) {
      err = std::max(err, difference(float(ha[c*P+p]), ref));
      err = std::max(err, difference(float(hb[c*P+p]), -ref));
    }
  }
  std::printf("triangle K=%d C=%d max_abs=%.6g\n", K, C, err);
  requireOk(err < 3e-3, "triangle gate");
  release(x); release(w); release(a); release(b); release(dm); release(db);
}

int main(int argc, char** argv) {
  requireOk(argc == 2 || argc == 3, "arguments");
  if (argc == 3) {
    SERVE_DONE_PATH = argv[2];
#if HAVE_PREVIEW
    requireOk(!writePreview(argv[1], "x", 1), "preview rejection");
    requireOk(access(argv[2], F_OK) != 0 && access((std::string(argv[1]) + ".tmp").c_str(), F_OK) != 0,
              "preview must not close the job or leave a partial file");
    std::fprintf(stderr, "continued after preview failure\n");
#endif
  }
  FILE* f = openNpy(argv[1], {2, 3});
  float data[] = {1, 2, 3, 4, 5, 6};
  requireOk(fwrite(data, sizeof(float), 6, f) == 6, "tiny payload");
  closeNpy(f, argv[1]);
  if (argc == 3) return 2;
  auto j = Json::parse("{\"s\":\"\\uD83D\\uDE80\",\"q\":-1.25e2}");
  requireOk(j.get("s") && j.get("s")->str == "\xf0\x9f\x9a\x80" &&
            j.get("q") && j.get("q")->num == -125., "json pair and exponent");
  setSource("ef2", PORT_SOURCE);
  pool(1024, 256); pool(1025, 256); pool(97, 128);
  bins(50); bins(65); norm(0); norm(1);
  if (triQuartersApply(64)) { tri(128, 64); tri(64, 128); }
  else std::puts("SKIP triangle repack (no tensor path)");
  return 0;
}
END_SOURCE
clang++ -std=c++17 -DHAVE_PREVIEW="$preview" -O2 -fobjc-arc -Icore -Ief2 -x objective-c++ "$tmp/check.mm" build/ef2-source.cpp \
  -x none build/core-{core,model,host}.o build/{gemm,tensor}-source.o \
  -Wl,-dead_strip -framework Metal -framework Foundation -o "$tmp/check"
"$tmp/check" "$tmp/shape.npy"
python3 - "$tmp/shape.npy" <<'END_PY'
import ast, struct, sys
with open(sys.argv[1], "rb") as f:
    assert f.read(8) == b"\x93NUMPY\x01\x00"
    h = ast.literal_eval(f.read(struct.unpack("<H", f.read(2))[0]).decode("ascii"))
    assert h == {"descr":"<f4", "fortran_order":False, "shape":(2,3)}
    assert struct.unpack("<6f", f.read()) == (1,2,3,4,5,6)
print("NPY contents match")
END_PY
if [[ "${1:-}" == "--npy-failure" ]]; then
  mkdir "$tmp/is-a-directory"
  for path in "$tmp/no-parent/a.npy" "$tmp/is-a-directory"; do
    code=0
    donefile="$tmp/${path##*/}.done"
    "$tmp/check" "$path" "$donefile" 2>"$tmp/err" || code=$?
    if [[ "$preview" == 1 ]] && ! grep -qx "continued after preview failure" "$tmp/err"; then
      cat "$tmp/err" >&2; echo "Preview failure ended the job" >&2; exit 1
    fi
    if [[ "$code" != 1 || -e "$path.tmp" ]] || ! grep -q 'cannot write' "$tmp/err" || ! grep -qx '1' "$donefile"; then
      cat "$tmp/err" >&2
      echo "Expected a failed job, no partial file and completion status 1" >&2; exit 1
    fi
  done
  echo "NPY open and rename failures reported"
fi

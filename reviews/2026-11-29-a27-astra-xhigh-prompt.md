## Context

- Model: a looped MoE, 24 layers, width 2304, 128 experts, top-8, fused gate_up 2304→2×1152 per expert. Layers 6-17 run three times per token on the same weights (P = 3). Metric: D_KL(Q8_0 ‖ quantized file) per token at P = 3; cross-file comparisons by G = geometric mean over 5 domains of the mean log KL ratio, document bootstrap 95% CI.
- Code refinement today: llama-quantize's IQ3_XXS scales are kept, codes are refined per expert to minimise eᵀ(G + 0.1·diag G)e, where e is the weight error row and G the pooled input Gram Σ x xᵀ over all routed tokens, all three visits pooled. This refiner gave the released file (G ≈ 0.95 against plain imatrix quantization in earlier steps).
- Thesis evidence: shared quantization error compounds across the loop. Tied noise on all three visits gave KL(all)/sum of single-visit KLs 1.14 [1.12, 1.16]; independent noise per visit 0.953 [0.934, 0.971]. Earlier visit splits ran 0.87-1.23, and the third visit contributed most.
- Proposed stage 3 objective (registered, no data yet): under linear response the loop layer's output error is eᵀ(Σₚ Σ_q aₚ a_q Cₚq)e, with Cₚₚ = Gₚ (visit-p Gram) and Cₚq (p≠q) the symmetrized sum of xₚ x_qᵀ over tokens routed to the same expert on visits p and q, aₚ visit p's output sensitivity. Same bytes, needs the loop, so visit-blind encoders cannot copy it.
- Pilot (registered): capture per-visit Grams for gate_up of loop layers 6, 7, 8, 12 on 400 chunks of the same calibration text; build M = Σ aₚ a_q Cₚq per expert in the pooled-Gram format so the refiner runs unchanged. Arms against the released file: (B) the owner's weights, (C) aₚ = 1 with cross terms. Rule: B's upper CI below 1 → register a 12-layer rebuild; lower bound above 1 → objective does not carry to KL; else unresolved. Limits: linear response; router gate weights are not in the Grams; four layers may be too small an effect.
- Inputs the owner may use for aₚ: (i) a per-visit test running today: layer 6's better gate_up tensor placed on visit 1 only, 2 only, 3 only, and all three, each scored as G against the base; reported ratio log G(all)/Σ log G(single); (ii) a coupling strength fitted so the model reproduces the tied-noise ratio 1.14.
- Open questions the owner faces: Is M positive semidefinite in general (the refiner assumes a PSD Gram)? How to pick aₚ without fitting to the evaluation set? Is the pilot's 4-layer effect resolvable? Should he review the patches first or write the function first? Is the 1-hour review worth it before any end-to-end check of the capture on the real model has run (that check is queued for tonight and compares the per-visit sums against the pooled capture)?

## Patch 0009 (the capture), for reference
```diff
Subject: [PATCH 09/10] imatrix : per-visit and cross-visit Gram capture for
 looped layers (GRAM_VISITS)

With GRAM_VISITS=P next to GRAM_DIR and GRAM_MATCH, matching MUL_MAT_ID weights get one Gram per visit and, for
tokens routed to the same expert on two visits, the symmetrized cross-visit product, instead of the pooled Gram.
Visit p is the p-th call for the weight in a ubatch. Files: <name>.vgram.p<p>.f32 and .vgram.x<pq>.f32 with their
.counts.i64. The accumulator is in visit-gram.h; test-visit-gram checks it against a brute-force reference.
---
 tests/CMakeLists.txt       |   4 +
 tests/test-visit-gram.cpp  | 141 +++++++++++++++++++++++++++++++++++
 tools/imatrix/imatrix.cpp  |  47 +++++++++++-
 tools/imatrix/visit-gram.h | 149 +++++++++++++++++++++++++++++++++++++
 4 files changed, 340 insertions(+), 1 deletion(-)
 create mode 100644 tests/test-visit-gram.cpp
 create mode 100644 tools/imatrix/visit-gram.h

diff --git a/tests/CMakeLists.txt b/tests/CMakeLists.txt
index 5b997e91b..af12b9921 100644
--- a/tests/CMakeLists.txt
+++ b/tests/CMakeLists.txt
@@ -191,6 +191,10 @@ if (NOT WIN32 OR NOT BUILD_SHARED_LIBS)
     llama_build_and_test(test-llama-grammar.cpp  LABEL behavior  LINK llama)
     llama_build_and_test(test-batch-alloc.cpp  LABEL behavior  LINK llama)
     llama_build_and_test(test-kv-cache.cpp LABEL behavior)
+    llama_build_and_test(test-visit-gram.cpp LABEL behavior)
+    if (APPLE)
+        target_link_libraries(test-visit-gram PRIVATE "-framework Accelerate")
+    endif()
     target_include_directories(test-kv-cache PRIVATE ${PROJECT_SOURCE_DIR}/src)
     llama_build_and_test(test-chat.cpp  LABEL behavior  WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
     target_include_directories(test-chat PRIVATE ${PROJECT_SOURCE_DIR}/tools/server)
diff --git a/tests/test-visit-gram.cpp b/tests/test-visit-gram.cpp
new file mode 100644
index 000000000..e5c053758
--- /dev/null
+++ b/tests/test-visit-gram.cpp
@@ -0,0 +1,141 @@
+// visit_grams (tools/imatrix/visit-gram.h) against a brute-force double-precision reference: random routing (distinct
+// experts per token), random inputs, several cycles of P visits with differing token counts, small flush batches.
+// Also checks that sum_p G[p] equals the pooled Gram, and that a malformed cycle and an unfinished cycle throw.
+
+#include "../tools/imatrix/visit-gram.h"
+
+#include <cmath>
+#include <cstdio>
+#include <random>
+#include <vector>
+
+static int fails = 0;
+
+static void check(bool ok, const char * what) {
+    if (!ok) { fprintf(stderr, "FAIL: %s\n", what); ++fails; }
+}
+
+static bool close(double a, double b) { return std::fabs(a - b) <= 1e-4 * (1.0 + std::fabs(b)); }
+
+int main() {
+    const int64_t ne0 = 6, n_as = 5, n_ids = 2;
+    const int     P = 3, n_pair = 3;
+    std::mt19937 rng(42);
+    std::normal_distribution<float> nd;
+
+    for (int64_t flush : {1, 3, 256}) {
+        visit_grams vg;
+        vg.init(ne0, n_as, P);
+        vg.flush_at = flush;
+        std::vector<double> G((size_t) P * n_as * ne0 * ne0, 0.0), C((size_t) n_pair * n_as * ne0 * ne0, 0.0), pooled((size_t) n_as * ne0 * ne0, 0.0);
+        std::vector<int64_t> NG((size_t) P * n_as, 0), NC((size_t) n_pair * n_as, 0);
+
+        for (int64_t n_tokens : {7, 4, 9}) {  // one cycle each
+            std::vector<std::vector<int32_t>> ids(P, std::vector<int32_t>(n_tokens * n_ids));
+            std::vector<std::vector<float>>   xs(P, std::vector<float>(n_tokens * n_ids * ne0));
+            for (int p = 0; p < P; ++p) {
+                for (int64_t t = 0; t < n_tokens; ++t) {
+                    const int32_t a = (int32_t) (rng() % n_as);
+                    int32_t b = (int32_t) (rng() % (n_as - 1));
+                    b += b >= a;
+                    ids[p][t * n_ids] = a; ids[p][t * n_ids + 1] = b;
+                }
+                for (auto & v : xs[p]) { v = nd(rng); }
+                vg.add(n_tokens, n_ids, ids[p].data(), xs[p].data());
+            }
+            for (int p = 0; p < P; ++p) {
+                for (int64_t t = 0; t < n_tokens; ++t) {
+                    for (int64_t k = 0; k < n_ids; ++k) {
+                        const int32_t e = ids[p][t * n_ids + k];
+                        const float * x = xs[p].data() + (t * n_ids + k) * ne0;
+                        ++NG[p * n_as + e];
+                        for (int64_t i = 0; i < ne0; ++i) {
+                            for (int64_t j = 0; j < ne0; ++j) {
+                                G[((p * n_as + e) * ne0 + i) * ne0 + j] += (double) x[i] * x[j];
+                                pooled[(e * ne0 + i) * ne0 + j] += (double) x[i] * x[j];
+                            }
+                        }
+                        for (int q = p + 1; q < P; ++q) {
+                            for (int64_t kq = 0; kq < n_ids; ++kq) {
+                                if (ids[q][t * n_ids + kq] != e) { continue; }
+                                const float * y = xs[q].data() + (t * n_ids + kq) * ne0;
+                                const int pi = vg.pair(p, q);
+                                ++NC[pi * n_as + e];
+                                for (int64_t i = 0; i < ne0; ++i) {
+                                    for (int64_t j = 0; j < ne0; ++j) {
+                                        C[((pi * n_as + e) * ne0 + i) * ne0 + j] += 0.5 * ((double) x[i] * y[j] + (double) y[i] * x[j]);
+                                    }
+                                }
+                            }
+                        }
+                    }
+                }
+            }
+        }
+        vg.finish();
+
+        bool g_ok = true, c_ok = true, n_ok = true, pool_ok = true;
+        for (int p = 0; p < P; ++p) {
+            for (int64_t e = 0; e < n_as; ++e) {
+                n_ok &= vg.ng[p * n_as + e] == NG[p * n_as + e];
+                for (int64_t i = 0; i < ne0; ++i) {
+                    for (int64_t j = i; j < ne0; ++j) {  // upper triangle is the valid part
+                        const size_t o = ((p * n_as + e) * ne0 + i) * ne0 + j;
+                        g_ok &= close(vg.g[o], G[o]);
+                    }
+                }
+            }
+        }
+        for (int64_t e = 0; e < n_as; ++e) {
+            for (int64_t i = 0; i < ne0; ++i) {
+                for (int64_t j = i; j < ne0; ++j) {
+                    double s = 0;
+                    for (int p = 0; p < P; ++p) { s += vg.g[((p * n_as + e) * ne0 + i) * ne0 + j]; }
+                    pool_ok &= close(s, pooled[(e * ne0 + i) * ne0 + j]);
+                }
+            }
+        }
+        for (int q = 0; q < n_pair; ++q) {
+            for (int64_t e = 0; e < n_as; ++e) {
+                n_ok &= vg.nc[q * n_as + e] == NC[q * n_as + e];
+                for (int64_t i = 0; i < ne0; ++i) {
+                    for (int64_t j = 0; j < ne0; ++j) {  // full and symmetric
+                        const size_t o = ((q * n_as + e) * ne0 + i) * ne0 + j;
+                        c_ok &= close(vg.c[o], C[o]);
+                    }
+                }
+            }
+        }
+        int64_t pairs = 0;
+        for (auto n : NC) { pairs += n; }
+        char msg[96];
+        snprintf(msg, sizeof msg, "per-visit Grams (flush %lld)", (long long) flush);  check(g_ok, msg);
+        snprintf(msg, sizeof msg, "cross-visit Grams (flush %lld)", (long long) flush); check(c_ok, msg);
+        snprintf(msg, sizeof msg, "counts (flush %lld)", (long long) flush);            check(n_ok, msg);
+        snprintf(msg, sizeof msg, "sum of visits = pooled (flush %lld)", (long long) flush); check(pool_ok, msg);
+        check(pairs > 0, "the random routing produced cross-visit pairs");
+    }
+
+    {   // a visit with another token count than visit 1 of its cycle
+        visit_grams vg; vg.init(ne0, n_as, P);
+        std::vector<int32_t> ids(8 * n_ids, 0); for (size_t i = 1; i < ids.size(); i += 2) { ids[i] = 1; }
+        std::vector<float> x(8 * n_ids * ne0, 1.0f);
+        vg.add(8, n_ids, ids.data(), x.data());
+        bool threw = false;
+        try { vg.add(7, n_ids, ids.data(), x.data()); } catch (const std::exception &) { threw = true; }
+        check(threw, "a visit with a different token count throws");
+    }
+    {   // finish in the middle of a cycle
+        visit_grams vg; vg.init(ne0, n_as, P);
+        std::vector<int32_t> ids(4 * n_ids, 0); for (size_t i = 1; i < ids.size(); i += 2) { ids[i] = 1; }
+        std::vector<float> x(4 * n_ids * ne0, 1.0f);
+        vg.add(4, n_ids, ids.data(), x.data());
+        bool threw = false;
+        try { vg.finish(); } catch (const std::exception &) { threw = true; }
+        check(threw, "finish after an incomplete cycle throws");
+    }
+
+    if (fails) { fprintf(stderr, "test-visit-gram: %d failure(s)\n", fails); return 1; }
+    printf("test-visit-gram: OK\n");
+    return 0;
+}
diff --git a/tools/imatrix/imatrix.cpp b/tools/imatrix/imatrix.cpp
index 11a6d32bc..f4a6e1fc2 100644
--- a/tools/imatrix/imatrix.cpp
+++ b/tools/imatrix/imatrix.cpp
@@ -18,6 +18,7 @@
 #include <thread>
 #include <unordered_map>
 #include <regex>
+#include "visit-gram.h"
 #include <cstdlib>
 #include <cstdio>
 
@@ -103,6 +104,10 @@ private:
 #endif
     }
     std::unordered_map<std::string, Gram>   m_grams;
+    // GRAM_VISITS=P (with GRAM_DIR, GRAM_MATCH): per-visit and cross-visit Grams instead of the pooled one, for weights
+    // that run P times per graph (visit-gram.h). Match only looped layers.
+    std::unordered_map<std::string, visit_grams> m_vgrams;
+    int gram_visits() const { static const int v = getenv("GRAM_VISITS") ? atoi(getenv("GRAM_VISITS")) : 0; return v; }
     int                                     m_gram_on = -1; // -1: env not read yet
     std::regex                              m_gram_re;
     bool gram_wanted(const std::string & wname) {
@@ -131,6 +136,29 @@ private:
 void IMatrixCollector::save_grams() {
     const char * dir = getenv("GRAM_DIR");
     if (!dir) { return; }
+    auto put = [](const std::string & path, const void * d, size_t size, size_t n) {
+        FILE * f = fopen(path.c_str(), "wb");
+        GGML_ASSERT(f && fwrite(d, size, n, f) == n);
+        fclose(f);
+    };
+    for (auto & [name, vg] : m_vgrams) {
+        try { vg.finish(); } catch (const std::exception & ex) { LOG_ERR("%s: %s: %s\n", __func__, name.c_str(), ex.what()); exit(1); }
+        const std::string base = std::string(dir) + "/" + name;
+        const size_t m = (size_t) vg.n_as * vg.ne0 * vg.ne0;
+        for (int p = 0; p < vg.P; ++p) {
+            const std::string b = base + ".vgram.p" + std::to_string(p + 1);
+            put(b + ".f32", vg.g.data() + p * m, sizeof(float), m);
+            put(b + ".counts.i64", vg.ng.data() + (size_t) p * vg.n_as, sizeof(int64_t), vg.n_as);
+            for (int q = p + 1; q < vg.P; ++q) {
+                const int k = vg.pair(p, q);
+                const std::string bx = base + ".vgram.x" + std::to_string(p + 1) + std::to_string(q + 1);
+                put(bx + ".f32", vg.c.data() + k * m, sizeof(float), m);
+                put(bx + ".counts.i64", vg.nc.data() + (size_t) k * vg.n_as, sizeof(int64_t), vg.n_as);
+            }
+        }
+        LOG_INF("%s: wrote %s.vgram.* (%d visits, %lld calls, %lld experts x %lld^2)\n", __func__, base.c_str(), vg.P,
+                (long long) vg.calls, (long long) vg.n_as, (long long) vg.ne0);
+    }
     for (auto & [name, gr] : m_grams) {
         for (int64_t ex = 0; ex < (int64_t) gr.pend.size(); ++ex) { gram_flush(gr, ex); }
         const std::string base = std::string(dir) + "/" + name;
@@ -717,7 +745,24 @@ bool IMatrixCollector::collect_imatrix(struct ggml_tensor * t, bool ask, void *
         }
 
 #ifdef __APPLE__
-        if (gram_wanted(wname)) {
+        if (gram_wanted(wname) && gram_visits() > 1) {
+            auto & vg = m_vgrams[wname];
+            if (vg.P == 0) {
+                vg.init(ne0, n_as, gram_visits());
+                if (getenv("GRAM_FLUSH")) { vg.flush_at = atoll(getenv("GRAM_FLUSH")); }
+            }
+            std::vector<int32_t> vid((size_t) n_tokens * n_ids);
+            std::vector<float>   vx((size_t) n_tokens * n_ids * ne0);
+            for (int64_t row = 0; row < n_tokens; ++row) {
+                for (int64_t idx = 0; idx < n_ids; ++idx) {
+                    vid[row * n_ids + idx] = *(const int32_t *) (m_ids.data() + row * ids->nb[1] + idx * ids->nb[0]);
+                    const float * x = (const float *) (data + (idx % src1->ne[1]) * src1->nb[1] + row * src1->nb[2]);
+                    std::copy(x, x + ne0, vx.data() + (row * n_ids + idx) * ne0);
+                }
+            }
+            try { vg.add(n_tokens, n_ids, vid.data(), vx.data()); }
+            catch (const std::exception & ex) { LOG_ERR("%s: %s: %s\n", __func__, wname.c_str(), ex.what()); exit(1); }
+        } else if (gram_wanted(wname)) {
             auto & gr = m_grams[wname];
             if (gr.g.empty()) {
                 gr.ne0 = ne0;
diff --git a/tools/imatrix/visit-gram.h b/tools/imatrix/visit-gram.h
new file mode 100644
index 000000000..eedda8b2b
--- /dev/null
+++ b/tools/imatrix/visit-gram.h
@@ -0,0 +1,149 @@
+#pragma once
+
+// Per-visit and cross-visit input Grams of a MUL_MAT_ID weight that runs P times per graph (the inkling2_loop core
+// layers run their experts P = 3 times per token on the same weights). Visit p of a cycle is the p-th call for the
+// weight; a cycle is one ubatch, so all P visits of a cycle see the same tokens. For each expert e:
+//
+//   G[p][e]  = sum over (token, slot) routed to e on visit p of x_p x_p^T                    (upper triangle valid)
+//   C[pq][e] = sum over tokens routed to e on both visits p < q of (x_p x_q^T + x_q x_p^T) / 2  (full, symmetric)
+//
+// with counts per visit and per pair. sum_p G[p] is the pooled Gram that GRAM_DIR writes without visits. How the
+// visits are weighted and combined is left to the analysis; this only collects.
+
+#include <cstdint>
+#include <stdexcept>
+#include <string>
+#include <vector>
+
+#ifdef __APPLE__
+#ifndef ACCELERATE_NEW_LAPACK
+#define ACCELERATE_NEW_LAPACK
+#endif
+#include <Accelerate/Accelerate.h>
+#endif
+
+struct visit_grams {
+    int64_t ne0 = 0, n_as = 0;
+    int     P = 0, n_pair = 0;
+    std::vector<float>   g, c;   // [P][n_as][ne0*ne0], [n_pair][n_as][ne0*ne0]
+    std::vector<int64_t> ng, nc; // [P][n_as], [n_pair][n_as]
+    int64_t calls = 0;
+    int64_t flush_at = 256;      // rows per expert gathered before one rank-k update
+
+    void init(int64_t ne0_, int64_t n_as_, int P_) {
+        ne0 = ne0_; n_as = n_as_; P = P_; n_pair = P * (P - 1) / 2;
+        g.assign((size_t) P * n_as * ne0 * ne0, 0.0f);
+        c.assign((size_t) n_pair * n_as * ne0 * ne0, 0.0f);
+        ng.assign((size_t) P * n_as, 0);
+        nc.assign((size_t) n_pair * n_as, 0);
+        pg.assign((size_t) P * n_as, {});
+        pa.assign((size_t) n_pair * n_as, {});
+        pb.assign((size_t) n_pair * n_as, {});
+        cyc_ids.assign(P, {});
+        cyc_x.assign(P, {});
+    }
+
+    // pair index of visits p < q (0-based): (0,1), (0,2), ..., (1,2), ...
+    int pair(int p, int q) const { return p * (2 * P - p - 1) / 2 + (q - p - 1); }
+
+    // one call: ids [n_tokens][n_ids] expert ids, x [n_tokens][n_ids][ne0] the input row each routed slot sees
+    void add(int64_t n_tokens, int64_t n_ids, const int32_t * ids, const float * x) {
+        const int p = (int) (calls % P);
+        if (p == 0) {
+            cyc_tokens = n_tokens; cyc_nids = n_ids;
+        } else if (n_tokens != cyc_tokens || n_ids != cyc_nids) {
+            throw std::runtime_error("visit_grams: visit " + std::to_string(p + 1) + " has " + std::to_string(n_tokens) +
+                                     " tokens, visit 1 had " + std::to_string(cyc_tokens) + " (is every matched weight looped P times?)");
+        }
+        cyc_ids[p].assign(ids, ids + n_tokens * n_ids);
+        cyc_x[p].assign(x, x + n_tokens * n_ids * ne0);
+        for (int64_t t = 0; t < n_tokens; ++t) {
+            for (int64_t k = 0; k < n_ids; ++k) {
+                const int32_t e = ids[t * n_ids + k];
+                if (e < 0 || e >= n_as) { throw std::runtime_error("visit_grams: expert id out of range"); }
+                auto & buf = pg[(size_t) p * n_as + e];
+                const float * xr = x + (t * n_ids + k) * ne0;
+                buf.insert(buf.end(), xr, xr + ne0);
+                if ((int64_t) (buf.size() / ne0) >= flush_at) { flush_g(p, e); }
+                for (int r = 0; r < p; ++r) {  // same token, same expert on an earlier visit of this cycle
+                    const int32_t * ir = cyc_ids[r].data() + t * n_ids;
+                    for (int64_t kr = 0; kr < n_ids; ++kr) {
+                        if (ir[kr] != e) { continue; }
+                        const int q = pair(r, p);
+                        auto & a = pa[(size_t) q * n_as + e];
+                        auto & b = pb[(size_t) q * n_as + e];
+                        const float * xa = cyc_x[r].data() + (t * n_ids + kr) * ne0;
+                        a.insert(a.end(), xa, xa + ne0);
+                        b.insert(b.end(), xr, xr + ne0);
+                        if ((int64_t) (a.size() / ne0) >= flush_at) { flush_c(q, e); }
+                        break;
+                    }
+                }
+            }
+        }
+        ++calls;
+    }
+
+    // flush everything and symmetrize the cross terms; call once, after the last cycle
+    void finish() {
+        if (calls % P != 0) {
+            throw std::runtime_error("visit_grams: " + std::to_string(calls) + " calls is not a multiple of " + std::to_string(P));
+        }
+        for (int p = 0; p < P; ++p) { for (int64_t e = 0; e < n_as; ++e) { flush_g(p, e); } }
+        for (int q = 0; q < n_pair; ++q) {
+            for (int64_t e = 0; e < n_as; ++e) {
+                flush_c(q, e);
+                float * m = c.data() + ((size_t) q * n_as + e) * ne0 * ne0;
+                for (int64_t i = 0; i < ne0; ++i) {
+                    for (int64_t j = i + 1; j < ne0; ++j) {
+                        const float s = 0.5f * (m[i * ne0 + j] + m[j * ne0 + i]);
+                        m[i * ne0 + j] = m[j * ne0 + i] = s;
+                    }
+                }
+            }
+        }
+    }
+
+  private:
+    int64_t cyc_tokens = -1, cyc_nids = -1;
+    std::vector<std::vector<int32_t>> cyc_ids;  // [P] this cycle's ids per visit
+    std::vector<std::vector<float>>   cyc_x;    // [P] this cycle's inputs per visit
+    std::vector<std::vector<float>>   pg, pa, pb;
+
+    void flush_g(int p, int64_t e) {
+        auto & buf = pg[(size_t) p * n_as + e];
+        const int64_t k = (int64_t) (buf.size() / ne0);
+        if (k == 0) { return; }
+        float * m = g.data() + ((size_t) p * n_as + e) * ne0 * ne0;
+#ifdef __APPLE__
+        cblas_ssyrk(CblasRowMajor, CblasUpper, CblasTrans, (int) ne0, (int) k, 1.0f, buf.data(), (int) ne0, 1.0f, m, (int) ne0);
+#else
+        for (int64_t r = 0; r < k; ++r) {
+            const float * xr = buf.data() + r * ne0;
+            for (int64_t i = 0; i < ne0; ++i) { for (int64_t j = i; j < ne0; ++j) { m[i * ne0 + j] += xr[i] * xr[j]; } }
+        }
+#endif
+        ng[(size_t) p * n_as + e] += k;
+        buf.clear();
+    }
+
+    void flush_c(int q, int64_t e) {
+        auto & a = pa[(size_t) q * n_as + e];
+        auto & b = pb[(size_t) q * n_as + e];
+        const int64_t k = (int64_t) (a.size() / ne0);
+        if (k == 0) { return; }
+        float * m = c.data() + ((size_t) q * n_as + e) * ne0 * ne0;
+#ifdef __APPLE__
+        cblas_sgemm(CblasRowMajor, CblasTrans, CblasNoTrans, (int) ne0, (int) ne0, (int) k, 1.0f, a.data(), (int) ne0,
+                    b.data(), (int) ne0, 1.0f, m, (int) ne0);
+#else
+        for (int64_t r = 0; r < k; ++r) {
+            const float * xa = a.data() + r * ne0;
+            const float * xb = b.data() + r * ne0;
+            for (int64_t i = 0; i < ne0; ++i) { for (int64_t j = 0; j < ne0; ++j) { m[i * ne0 + j] += xa[i] * xb[j]; } }
+        }
+#endif
+        nc[(size_t) q * n_as + e] += k;
+        a.clear(); b.clear();
+    }
+};
```

## Changes since

- The owner has delegated everything: the assistant writes the combination function and all tooling; an outside-model review replaces his diff review. The goal right now is the best Hugging Face quant at or below Unsloth's UD-IQ3_XXS size (11.66 GB), beating it on KL; a thesis may follow. Current base v2c-A is 96.6 MB under that cap. A price list on v2c-A is running: promoting gate_up to Unsloth's types gave G 0.955 [0.939, 0.972], attention 0.975 [0.963, 0.987]; a combined promoted file "U" ties UD (1.005 [0.987, 1.023]) but is over budget; candidates that fit the cap are built this afternoon.
- A deciding reviewer ruled on the first two reviews (verbatim below). Decided: review only the callback before tonight; a tagged trace (ubatch, visit, token position, unique expert ids per token and visit, independent reconstruction of pair counts and sampled cross entries for one expert) is the acceptance check; M = Σ aₚ²Gₚ + 2Σ_{p<q} aₚa_qCₚq, FP64, tested against explicit outer products and the single-visit limit; B's weights from independent sensitivity probes on disjoint calibration text (or the pilot becomes C only); 1.14 is a diagnostic, no coupling fit; A′ and D added as secondary; B vs release keeps the registered rule; detectable shift estimated from historical paired document scores.
- Resources: 48 GB unified-memory Mac, one heavy job at a time under a GPU lock; 176 GiB free disk. Raw per-visit Grams 16.3 GB per layer; the combined M is 2.7 GB per layer, so raw files can be deleted after combining. A pooled 400-chunk capture of four layers took about 50 min; a per-visit single-layer capture is guessed at about 1 h (not measured). One DV scoring of a file takes about 56 min.
- GPU queue now: the price list and two candidates (until about 19:00 today), a one-hour window for another project, a model-generated-calibration pilot (about 9 h), then the 20-min capture check, then a 1-h precision check.

## Deciding reviewer's ruling (verbatim)
1. [inference] **A wins on timing.** Review 0009’s callback before tonight’s run and defer the full hour. The unit test starts at `visit_grams::add`, after the callback has identified the weight and copied the routed inputs. Keep 0008 as the pooled reference. The owner reviews callback ordering, tensor strides, and the exact layer-6 match now, then completes the broader review before the 400-chunk runs.

2. [measured] **The memory concern is real, and the run plan already addresses the four-layer allocation.** The six dense FP32 arrays take 16.31 GB (15.19 GiB) per layer before buffers and model memory. Keeping all twelve layers’ raw captures would take 195.69 GB on disk. Both production paths are Apple-guarded, while the accumulator test has a portable fallback. The assistant checks host headroom and file sizes on the target build and keeps the scheduled one-layer-per-run plan.

3. [inference] **A’s tagged trace is the acceptance check.** Modulo three and equal shapes can group three different ubatches, and a row permutation can preserve the pooled sum. B’s count bounds and absolute-value Cauchy–Schwarz check are useful smoke tests. The 6% co-routing benchmark assumes uniform, independent routing. The assistant traces actual ubatch, logical visit, and stable token identity, verifies unique expert IDs per token and visit, independently reconstructs all three pair counts and sampled cross entries for one expert, and compares pooled counts exactly and Gram sums within a scale-aware FP32 tolerance.

4. [inference] **\(M\) is PSD in exact arithmetic.** For one expert, let \(z_{tp}\) be the aligned input, zero when unrouted. Then
   \[
   M=\sum_t\left(\sum_p a_pz_{tp}\right)\left(\sum_p a_pz_{tp}\right)^\top
    =\sum_p a_p^2G_p+2\sum_{p<q}a_pa_qC_{pq}.
   \]
   This holds for real weights of either sign. Dropping the factor of two still gives a PSD convex average with the diagonal-only objective, so a PSD check alone misses that bug. The owner writes the combiner using raw sums, the valid upper triangles, and FP64 arithmetic before export, and checks direct outer products and the single-visit limit before relying on refiner damping.

5. [inference] **Use independent sensitivity probes for B.** Today’s DV tensor swaps measure changes around existing quantization error and reuse the pilot documents. Their log-ratio denominator can also nearly cancel. Estimate \(a_p^2\) per layer from small, matched single-visit perturbations on disjoint calibration documents, dividing downstream Fisher-weighted logit response energy by the corresponding local Gram error energy. This estimates diagonal sensitivity. The cross terms still assume aligned downstream responses, and the capture omits router gate magnitudes. [Local KL expansion](https://jmlr.org/papers/volume18/14-467/14-467.pdf)

   The assistant scripts the probes. The owner freezes normalized relative weights before pilot scoring, or prospectively amends the pilot to C only if independent probes are unavailable.

6. [inference] **Use 1.14 as a diagnostic target.** It gives one aggregate constraint across three visit pairs. B’s trace shortcut gives a ratio of expected proxy energies for matched isotropic noise. With the actual perturbations, use their quadratic energies and match layer coverage and aggregation. A gap such as 1.02 versus 1.14 would show proxy mismatch under those conditions, with several possible causes. A’s coupling interpolation preserves PSD for multipliers in \([0,1]\), but a fit would add a parameter to the registered model. The assistant reports the matched proxy ratio and keeps coupling fitting out of this pilot.

7. [inference] **Add B’s controls and retain the registered release comparison.** The new capture uses the same model and calibration data, so B’s proposed calibration confound is absent. FP32 accumulation order and unknown refiner reproducibility still matter. A′, the rerun on summed visit Grams, measures that baseline drift. D, the weighted diagonal-only arm, lets B versus D isolate cross terms at fixed weights. The owner records these as secondary comparisons before scoring, and the assistant reproduces the original pooled run and builds A′ and D with matched refiner settings.

8. [needs source] **Four-layer resolution is unknown.** The earlier 5% refiner gain and the 14% tied-noise excess cannot calibrate B’s 1% forecast or a 2% proxy cutoff. The 400 chunks estimate Grams. Paired evaluation documents determine interval width. The assistant estimates detectable shifts from comparable historical paired document scores and recomputes \(G=\exp(\frac15\sum_d L_d)\), with \(L_d\) the registered domain mean log KL ratio, in each paired document-bootstrap replicate.

9. [inference] **Apply the registered rule to B versus the release.** An upper bound below 1 triggers registration of a 12-layer rebuild. A lower bound above 1 establishes worse KL for this four-layer implementation. An interval touching or crossing 1 leaves it unresolved. The owner applies that rule and limits the conclusion to the tested implementation.

10. [inference] **Order of moves.** The owner reviews the callback, then the assistant instruments and verifies the layer-6 capture tonight. The assistant runs independent sensitivity probes and checks evaluation precision. The owner freezes the weights, writes the combiner, and finishes patch review. The assistant validates the files and combiner, captures each pilot layer, and runs the pilot and controls. The owner makes the rebuild decision from the registered interval.

## Your job

You are the final technical decider. Settle each open question below with one decision, a one-line reason, and who does what. Labels [measured] / [inference] / [needs source]. Numbered list, under 1200 words. Do not reopen points the ruling settled unless you find an error in it; say so explicitly if you do.

1. Sensitivity probes for B: build them (design: what perturbation, what response, on which text, how many chunks, cost), or drop B and run C as the primary with D secondary? Weigh against the release goal and the expected effect size.
2. The tagged trace: concrete design inside the imatrix callback. How to get a ubatch identity and a token identity that are independent of the call counter (the callback sees tensors by name during graph evaluation); what to dump, for how many cycles; what the analysis asserts. Hard layer guard in the hook (fail unless the matched weight is a looped layer), yes or no, and how without hardcoding the model.
3. Pilot scale: four layers as registered, or go directly to all 12 loop layers with combine-and-delete per layer? What gate decides?
4. A proxy forecast (relative drop of eᵀMe after re-refining under M) as a gate before KL runs: use it, and with what threshold, or not?
5. GPU queue order for the release goal: should the capture check (with the trace) and the stage-3 captures run before the 9-hour calibration pilot, after it, or interleaved?
6. The 1.14 diagnostic: report only, or a stop rule for stage 3? If a stop rule, give it.
7. Anything in patch 0009's callback or the ruling that is wrong.

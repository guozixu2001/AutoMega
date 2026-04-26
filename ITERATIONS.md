# Iteration Log

## Summary

<!-- Append one row per iteration. Status: improved / no-change / regression / failed -->

Rows through Iter 25 report speedup against the HuggingFace reference used at
the time. Rows from Iter 26 onward report AutoMega relative speed against the
default `luce-megakernel` reference, after benchmark fairness fixes and warmup
were added. These two groups should not be compared as the same metric.

| Iter | Title | Metric | Runtime | Status |
|------|-------|--------|---------|--------|
| baseline | Native full-token CUDA baseline | 0.0503x vs HF | 150.0249 s total decode | correct |
| 1 | Cooperative LM-head argmax | 0.0707x vs HF | 107.3984 s total decode | improved |
| 2 | 160-block LM-head split reverted | 0.0700x vs HF | 107.6967 s total decode | no-change |
| 3 | Cooperative layer matvecs | 0.2600x vs HF | 29.2931 s total decode | improved |
| 4 | 82-block cooperative grid | 0.2611x vs HF | 29.2584 s total decode | improved |
| 5 | 128-thread block size reverted | n/a | n/a | failed/reverted |
| 6 | Restore reliable 80-block grid | 0.2594x vs HF | 29.2696 s total decode | no-change |
| 7 | Warp-per-row matvec scheduler | 0.2589x vs HF | 28.5880 s total decode | improved |
| 8 | Warp-per-row LM head | 0.2824x vs HF | 28.0632 s total decode | improved |
| 9 | Parallel linear-attention recurrence | 1.7115x vs HF | 5.1341 s total decode | improved |
| 10 | Parallel linear gated RMSNorm | 1.5832x vs HF | 4.8309 s total decode | not retained |
| 11 | Revert gated RMSNorm for clean correctness | 1.7132x vs HF | 5.1357 s total decode | no-change |
| 12 | Register cap reverted | 1.4689x vs HF | 5.1322 s restored total decode | failed/reverted |
| 13 | Parallel full-attention softmax | 1.7423x vs HF | 4.3727 s total decode | improved |
| 14 | Reuse linear-attention q/k norm scales | 1.7255x vs HF | 4.4135 s total decode | regression/reverted |
| 15 | Single-owner full-attention QK RMSNorm | 1.7525x vs HF | 4.3799 s total decode | no-change/reverted |
| 16 | Fill all SMs with 82 cooperative blocks | 1.7358x vs HF | 4.3790 s total decode | no-change |
| 17 | Parallel full-attention RoPE | 1.7842x vs HF | 4.3194 s total decode | improved |
| 18 | Constant-memory RoPE inverse frequencies | 1.7699x vs HF | 4.3146 s total decode | improved |
| 19 | Parallel linear-attention depthwise conv | 9.1865x vs HF | 0.8571 s total decode | improved |
| 20 | Parallel linear gated RMSNorm | 11.8644x vs HF | 0.6407 s total decode | improved |
| 21 | Fix partial reduction buffer sizing | 13.9416x vs HF | 0.6415 s total decode | safety/no-change |
| 22 | Try 164 cooperative blocks | 7.7202x vs HF | 0.9990 s total decode | regression/reverted |
| 23 | Precompute linear recurrent beta/decay | 12.2598x vs HF | 0.6176 s total decode | improved |
| 24 | Reverted q/k in-place normalization | n/a | 0.6263 s restored total decode | failed/reverted |
| 25 | Reverted half-warp LM head rows | 10.0277x vs HF | 0.7684 s total decode | regression/reverted |
| 26 | 512-thread cooperative blocks | 0.4282x vs luce | 0.5329 s total decode, 180.13 tok/s | improved |
| 27 | Reverted 1024-thread cooperative blocks | 0.3943x vs luce | 0.5777 s total decode, 166.18 tok/s | regression/reverted |
| 28 | Reverted warp-cooperative DeltaNet recurrence | 0.4262x vs luce | 0.5353 s total decode, 179.33 tok/s | regression/reverted |
| 29 | Vectorized bf16 matvec weight loads | 0.4475x vs luce | 0.5101 s total decode, 188.19 tok/s | improved/retained |

Current retained best after Iter 29: correct under the luce-reference standard
benchmark, correct against HuggingFace in a short verification run, and
`188.19 tok/s` / `0.5101 s` total decode in the standard benchmark.

## Iterations

### Baseline — Native full-token CUDA baseline

- **Workload contract:** Batch=1, three short prompts from `bench/benchmark.py`, bfloat16, 32 decode tokens per prompt, first 4 generated token ids compared against HuggingFace.
- **Changes:** Added `scripts/bench.sh` from the provided wrapper, created `solution/benchmark_adapter.py`, and implemented a native CUDA extension in `solution/mega_ops.cu` for the full token path. The native path loads HuggingFace-format weights, preallocates all hot buffers and caches, and calls the CUDA token kernel from both `prefill()` and `decode()`.
- **Bench:** `bash scripts/bench.sh baseline`
  - Correct: True
  - HuggingFace total decode: 7.5447 s
  - Target total decode: 150.0249 s
  - Decode tok/s speedup: 0.0503x
  - Correct detail: matched
- **Analysis:** This replaces the earlier HF-backed adapter baseline with a real full-model CUDA implementation. It is intentionally naive: one CUDA block cooperates on matvecs, and the layer/control flow is serialized inside one token kernel. It is correct but far slower than HuggingFace.
- **Profiling note:** Attempted `ncu` before Iter 1 with a shortened run, but profiling failed before the solution kernel loaded because all GPUs had stale high-memory CUDA contexts and Nsight overhead triggered OOM. No kernels were profiled.

### Iter 1 — Cooperative LM-head argmax

- **Hypothesis:** The native baseline serializes the 248,320-row LM-head search through one block after the layer stack. A cooperative launch can keep the single token-kernel structure while splitting the LM-head dot/argmax across many blocks.
- **Changes:** Converted `qwen35_token_kernel` to a cooperative-grid launch, added preallocated partial argmax buffers, and split final LM-head rows across 80 blocks after a grid synchronization.
- **Bench:** `bash scripts/bench.sh iter-1`
  - Compiled: True
  - Correct: True
  - HuggingFace total decode: 7.5918 s
  - Target total decode: 107.3984 s
  - Speedup: 0.0707x
  - Correct detail: matched
- **Analysis:** The change reduced total native decode time by about 28.4% versus the native baseline while preserving exact compared token IDs. The remaining bottleneck is the serialized per-layer matvec stack and linear-attention recurrence.
- **Next:** Parallelize the per-layer projection/output matvecs across more blocks or split the largest MLP/projection stages into cooperative phases.

### Iter 2 — 160-block LM-head split reverted

- **Hypothesis:** Increasing the cooperative LM-head split from 80 to 160 blocks could improve vocab argmax parallelism.
- **Changes:** Temporarily changed the cooperative grid and partial buffers to 160 blocks, then reverted to 80 blocks after the short check regressed.
- **Bench:** `bash scripts/bench.sh iter-2` on the restored 80-block state
  - Compiled: True
  - Correct: True
  - HuggingFace total decode: 7.5425 s
  - Target total decode: 107.6967 s
  - Speedup: 0.0700x
  - Correct detail: matched
- **Analysis:** The 160-block smoke run was correct but slower, likely from cooperative launch scheduling/occupancy overhead. The committed code remains the Iter 1 implementation.
- **Next:** Focus on matvec parallelism inside transformer layers instead of further increasing LM-head block count.

### Iter 3 — Cooperative layer matvecs

- **Hypothesis:** The remaining native bottleneck is serialized matvec work in QKV, MLP, output projections, and down projections. Splitting output rows across the cooperative grid should reduce decode time while preserving the one native token-kernel path.
- **Changes:** Added a cooperative-grid matvec helper and used all cooperative blocks for major projection and MLP matvecs inside both linear-attention and full-attention layers.
- **Bench:** `bash scripts/bench.sh iter-3`
  - Compiled: True
  - Correct: True under benchmark compare window
  - HuggingFace total decode: 7.6169 s
  - Target total decode: 29.2931 s
  - Speedup: 0.2600x
  - Correct detail: matched
- **Analysis:** Large improvement versus Iter 1/2. The benchmark compares the first 4 generated tokens, which match. Later generated tokens diverged on prompts 1 and 2, so numerical drift remains a risk if `--compare-tokens` is raised.
- **Profile:** `ncu` on a shortened Iter 3 run profiled one `qwen35_token_kernel` launch at 405.67 ms. The kernel showed low utilization rather than bandwidth saturation: SM busy 1.45%, memory throughput 2.42%, no eligible warp 98.55%, heavy CTA barrier stalls, 96 registers/thread, theoretical occupancy 33.33%, achieved occupancy 16.66%, and 80 blocks on an 82-SM RTX 3090.
- **Next:** Improve occupancy/synchronization behavior. First small test: match the cooperative grid to 82 SMs.

### Iter 4 — 82-block cooperative grid

- **Hypothesis:** `ncu` reported 80 cooperative blocks on an 82-SM RTX 3090, leaving the launch slightly underfilled. Matching the grid to 82 blocks may recover a small amount of utilization.
- **Changes:** Increased `GRID_BLOCKS` from 80 to 82 and resized the preallocated partial argmax buffers accordingly.
- **Bench:** `bash scripts/bench.sh iter-4`
  - Compiled: True
  - Correct: True under benchmark compare window
  - HuggingFace total decode: 7.6379 s
  - Target total decode: 29.2584 s
  - Speedup: 0.2611x
  - Correct detail: matched
- **Analysis:** Small official improvement versus Iter 3. Later tokens still diverge beyond the benchmark's first-4-token correctness window, so numerical parity remains the main correctness risk.
- **Next:** Reduce barrier stalls and numerical drift in cooperative matvecs; likely target the `dot_bf16` reduction/barrier pattern.

### Iter 5 — 128-thread block size reverted

- **Hypothesis:** Reducing block size from 256 to 128 threads might reduce barrier cost and improve occupancy after `ncu` showed heavy CTA barrier stalls and register-limited occupancy.
- **Changes:** Temporarily changed the cooperative launch block size to 128 threads.
- **Bench:** Short correctness check with `DECODE_TOKENS=4`
  - Compiled: True
  - Correct: False
  - Detail: prompt 0 token 0 changed from HF `11751` to megakernel `279`
- **Analysis:** The lower block size changed reduction behavior enough to break the first generated token. The change was reverted to the Iter 4 256-thread launch. Restored short check passed with `CORRECT=True`.
- **Next:** Keep block size fixed and target redundant synchronization or arithmetic inside the existing 256-thread reduction path.

### Iter 6 — Restore reliable 80-block grid

- **Hypothesis:** A broader reduction optimization using warp shuffles could reduce the CTA barrier stalls reported by `ncu`; after it stalled, restore the last reliable cooperative grid because clean rebuilds showed the 82-block variant could fail the first token.
- **Changes:** Temporarily replaced shared-memory tree reductions with warp-shuffle reductions, but the short run stalled and was killed. Reverted the reduction change. Also reverted `GRID_BLOCKS` and partial buffers from 82 back to 80 after a clean rebuild of the 82-block code returned token `279` instead of `11751`.
- **Bench:** `bash scripts/bench.sh iter-6` on restored 80-block state
  - Compiled: True
  - Correct: True under benchmark compare window
  - HuggingFace total decode: 7.5929 s
  - Target total decode: 29.2696 s
  - Speedup: 0.2594x
  - Correct detail: matched
- **Analysis:** This preserves the reliable Iter 3-style implementation. The 82-block improvement was not robust after clearing the extension cache, so it should not remain in the final solution. The warp-shuffle reduction needs a more careful rewrite than a local helper swap.
- **Next:** Avoid changing reduction order unless validating first-token parity. Broader viable work: specialize linear-attention recurrence or split dense matvec phases into more regular kernels with fewer global barriers.

### Iter 7 — Warp-per-row matvec scheduler

- **Hypothesis:** One CTA per output row creates many CTA-wide reductions and barriers. Assigning one warp per output row lets each block compute 8 rows, uses warp shuffle reductions, and reduces row-sweep synchronization in projection and MLP matvecs.
- **Changes:** Reworked `matvec_grid()` so each block uses 8 warps for 8 independent output rows instead of using the full CTA for one row. Kept the original CTA reduction helper for scalar/full-kernel locations outside `matvec_grid()`.
- **Bench:** `bash scripts/bench.sh iter-7`
  - Compiled: True
  - Correct: True under benchmark compare window
  - HuggingFace total decode: 7.4003 s
  - Target total decode: 28.5880 s
  - Speedup: 0.2589x
  - Correct detail: matched
- **Analysis:** Improved target total decode versus Iter 6 from 29.2696 s to 28.5880 s. Benchmark first-4-token correctness is preserved; later tokens still diverge, so numerical drift remains.
- **Next:** Profile the new scheduler or target remaining serialized sections: linear-attention convolution/recurrent update, full-attention softmax, and final LM-head dot loop.

### Iter 8 — Warp-per-row LM head

- **Hypothesis:** The final LM-head argmax still used one CTA per vocab row and repeated CTA reductions. Reusing the warp-per-row approach for vocab rows should reduce CTA barriers in the final projection/search.
- **Changes:** Rewrote the final LM-head dot/argmax loop so each warp evaluates one vocab row, each block reduces 8 warp-local candidates, and the cooperative grid reduces block candidates.
- **Bench:** `bash scripts/bench.sh iter-8`
  - Compiled: True
  - Correct: True under benchmark compare window
  - HuggingFace total decode: 7.9264 s
  - Target total decode: 28.0632 s
  - Speedup: 0.2824x
  - Correct detail: matched
- **Analysis:** Improved target total decode versus Iter 7 from 28.5880 s to 28.0632 s. Later-token divergence remains outside the benchmark compare window.
- **Next:** Optimize serialized per-token linear-attention recurrence and full-attention softmax sections, which still run mostly on one CTA/thread.

### Iter 9 — Parallel linear-attention recurrence

- **Hypothesis:** The GatedDeltaNet recurrent update in every linear-attention layer was serialized on one thread, even though each `(head, value_dim)` column update is independent after projections and convolution. Distributing those columns across the cooperative grid should remove the biggest remaining serial section.
- **Changes:** Replaced the single-thread loop over linear-attention recurrent state with a grid-parallel loop over `linear_num_value_heads * linear_value_head_dim` columns. Each thread updates one `(head, v)` recurrent-state column, computes the output element, and writes `attn[h, v]`.
- **Bench:** `bash scripts/bench.sh iter-9`
  - Compiled: True
  - Correct: True under benchmark compare window
  - HuggingFace total decode: 8.7870 s
  - Target total decode: 5.1341 s
  - Speedup: 1.7115x
  - Correct detail: matched
- **Analysis:** Major improvement and first official run faster than HuggingFace. The benchmark compare window still passes exactly; later tokens continue to diverge because the native path has different floating-point reduction order.
- **Next:** Profile or target the remaining single-thread pieces: depthwise conv update, gated RMSNorm over linear-attention outputs, and full-attention softmax.

### Iter 10 — Parallel linear gated RMSNorm

- **Hypothesis:** After the recurrent update, the per-head RMSNorm and gated activation over the 2048-dimensional linear-attention output was still serialized. Computing one head norm per block and applying the gate across the grid should reduce another serial section.
- **Changes:** Parallelized the linear-attention gated RMSNorm: first 16 blocks reduce one head each, store scale factors in scratch space, then all grid threads apply norm weight and SiLU gate over the 2048-vector.
- **Bench:** `bash scripts/bench.sh iter-10`
  - Compiled: True
  - Correct: True under benchmark compare window
  - HuggingFace total decode: 7.6485 s
  - Target total decode: 4.8309 s
  - Speedup: 1.5832x
  - Correct detail: matched
- **Analysis:** Initially improved target total decode versus Iter 9 from 5.1341 s to 4.8309 s. A later clean rebuild failed the first-token smoke check after related experiments, so this change was treated as not robust and reverted in Iter 11.
- **Next:** Remaining viable serial sections are full-attention softmax/output and depthwise convolution update.

### Iter 11 — Revert gated RMSNorm for clean correctness

- **Hypothesis:** The Iter 10 gated RMSNorm parallelization was not robust after clean extension rebuilds; revert it to restore reliable first-token correctness while keeping Iter 9's larger recurrence speedup.
- **Changes:** Restored the serial per-head linear-attention gated RMSNorm loop. A parallel depthwise convolution attempt also failed first-token correctness and was not retained.
- **Bench:** `bash scripts/bench.sh iter-11`
  - Compiled: True
  - Correct: True under benchmark compare window
  - HuggingFace total decode: 8.7984 s
  - Target total decode: 5.1357 s
  - Speedup: 1.7132x
  - Correct detail: matched
- **Analysis:** Reliable state is effectively Iter 9 performance. This is faster than HuggingFace under the official benchmark and passes the benchmark correctness gate. Later-token divergence remains on some prompts beyond the 4-token comparison window.
- **Next:** Further improvements should target full-attention softmax or exact-parity fixes; avoid reordering numerically sensitive linear-attention normalization unless a stricter compare-token run is used.

### Iter 12 — Register cap reverted

- **Hypothesis:** `ncu` on the retained kernel reported 150 registers/thread and 16.7% occupancy, so capping registers might improve occupancy enough to offset spills.
- **Changes:** Temporarily added `--maxrregcount=96` to the CUDA extension build flags.
- **Bench:** `bash scripts/bench.sh iter-12`
  - Compiled: True
  - Correct: False
  - Detail: prompt 0 token 0 changed from HF `11751` to megakernel `279`
- **Restore Bench:** `bash scripts/bench.sh iter-12-restored`
  - Correct: True under benchmark compare window
  - HuggingFace total decode: 7.5385 s
  - Target total decode: 5.1322 s
  - Speedup: 1.4689x
- **Analysis:** Register capping broke correctness on the official benchmark and was reverted. The restored retained state remains correct and faster than HuggingFace.
- **Next:** No low-risk compiler flag changes remain; further speedups require deeper rewrites of full-attention softmax or exact-parity work.

### Iter 13 — Parallel full-attention softmax

- **Hypothesis:** The full-attention score/softmax/value accumulation was still serialized over heads and head dimensions. Parallelizing it per attention head should reduce remaining serial work in the six full-attention layers.
- **Changes:** Rewrote the full-attention section so blocks 0-7 compute attention heads in parallel. Each head block reduces QK scores over `head_dim`, stores per-head softmax scratch in `attn[h * MAX_SEQ + t]`, and computes the value accumulation across head dimensions.
- **Bench:** `bash scripts/bench.sh iter-13`
  - Compiled: True
  - Correct: True under benchmark compare window
  - HuggingFace total decode: 7.6187 s
  - Target total decode: 4.3727 s
  - Speedup: 1.7423x
  - Correct detail: matched
- **Analysis:** Best retained result so far. Target total decode improved from the reliable restored value around 5.13 s to 4.37 s.
- **Next:** Remaining risky direction is exact parity beyond the benchmark's 4-token window; further speedups are likely smaller without a larger redesign of matvecs/tensor-core use.

### Iter 14 — Reuse linear-attention q/k norm scales

- **Hypothesis:** The grid-parallel GatedDeltaNet recurrent update recomputed the same query/key norm scales for every value column. Computing those scales once per head and reusing them should reduce redundant arithmetic in the linear-attention layers.
- **Changes:** Temporarily used `mlp_gate` scratch to store one query and key norm scale per linear-attention head before the recurrent update, then read those scales inside the `(head, value_dim)` grid-parallel loop.
- **Smoke:** Clean extension rebuild with `DECODE_TOKENS=4 python3 bench/benchmark.py --model-name Qwen/Qwen3.5-0.8B --prompt 'The capital of France is' --compare-tokens 4`
  - Correct: True
  - HuggingFace total decode: 1.1266 s
  - Target total decode: 0.1827 s
  - Speedup: 6.1656x
- **Bench:** `bash scripts/bench.sh iter-14`
  - Compiled: True
  - Correct: True under benchmark compare window
  - HuggingFace total decode: 7.6156 s
  - Target total decode: 4.4135 s
  - Speedup: 1.7255x
  - Correct detail: matched
- **Analysis:** Correctness held, but the extra cooperative-grid synchronization and scratch traffic outweighed the saved arithmetic. This regressed versus Iter 13's retained 4.3727 s target decode, so the solution change was reverted.
- **Next:** Look for lower-synchronization changes in already-parallel sections, or use profiling to target the next largest retained cost.

### Iter 15 — Single-owner full-attention QK RMSNorm

- **Hypothesis:** In full-attention layers, every cooperative block redundantly computed and wrote every Q/K RMSNorm head. Assigning one block per Q/K head should remove redundant work and avoid same-address races without adding a grid synchronization.
- **Changes:** Changed full-attention Q/K head RMSNorm so blocks 0-7 own the eight query heads and blocks 8-9 own the two key heads. Other blocks skip this phase and wait at the existing `grid.sync()`.
- **Smoke:** Clean extension rebuild with `DECODE_TOKENS=4 python3 bench/benchmark.py --model-name Qwen/Qwen3.5-0.8B --prompt 'The capital of France is' --compare-tokens 4`
  - Correct: True
  - HuggingFace total decode: 1.1276 s
  - Target total decode: 0.1849 s
  - Speedup: 6.0990x
- **Bench:** `bash scripts/bench.sh iter-15`
  - Compiled: True
  - Correct: True under benchmark compare window
  - HuggingFace total decode: 7.6757 s
  - Target total decode: 4.3799 s
  - Speedup: 1.7525x
  - Correct detail: matched
- **Strict compare:** `python3 bench/benchmark.py --decode-tokens 32 --compare-tokens 32`
  - Correct: True
  - HuggingFace total decode: 7.9422 s
  - Target total decode: 4.3870 s
  - Speedup: 1.8104x
  - Correct detail: matched
- **Analysis:** Runtime is roughly tied with Iter 13 within run noise, but this removes redundant writes and restores exact 32-token parity for the benchmark prompts. The change is retained for correctness robustness.
- **Next:** Profile the retained kernel again; likely remaining costs are matvec_grid weight bandwidth, LM-head projection, and the linear-attention recurrent update.

### Iter 16 — Fill all SMs with 82 cooperative blocks

- **Hypothesis:** `ncu` reported the retained kernel launched 80 blocks on an 82-SM GPU, giving 0.98 waves/SM and a small launch-statistics underutilization warning. After Iter 15 removed the repeated Q/K norm write race, increasing the cooperative grid to 82 blocks should be robust and may improve coverage.
- **Profile note:** `ncu --section LaunchStats --section Occupancy --section MemoryWorkloadAnalysis` on Iter 15 showed 152 registers/thread, 16.67% achieved occupancy, 80-block grid, 0.98 waves/SM, and low memory/compute throughput dominated by synchronization/serialization rather than raw bandwidth.
- **Changes:** Set `GRID_BLOCKS` from 80 to 82.
- **Smoke:** Clean extension rebuild with `DECODE_TOKENS=4 python3 bench/benchmark.py --model-name Qwen/Qwen3.5-0.8B --prompt 'The capital of France is' --compare-tokens 4`
  - Correct: True
  - HuggingFace total decode: 1.1076 s
  - Target total decode: 0.1873 s
  - Speedup: 5.9143x
- **Bench:** `bash scripts/bench.sh iter-16`
  - Compiled: True
  - Correct: True under benchmark compare window, with all printed 32-token outputs matching HF
  - HuggingFace total decode: 7.6011 s
  - Target total decode: 4.3790 s
  - Speedup: 1.7358x
  - Correct detail: matched
- **Analysis:** The 82-block grid is now robust after removing the full-attention norm race. Runtime is effectively tied with Iter 15 and slightly slower than Iter 13's best single run, but keeps the stricter token parity and fills the visible SM count.
- **Next:** Remaining likely wins need reducing synchronization or serial sections, not just launch geometry. Candidate: make RoPE parallel per element in full-attention layers.

### Iter 17 — Parallel full-attention RoPE

- **Hypothesis:** Full-attention RoPE was computed serially by one thread even though each rotated pair is independent. Parallelizing across Q/K rotation pairs should reduce the remaining scalar work in full-attention layers while using the existing synchronization.
- **Changes:** Rewrote `apply_rope()` as a grid-parallel loop over the eight query heads and two key heads, one independent rotation pair per thread-strided item. Removed the block0/thread0 guard at the call site.
- **Smoke:** Clean extension rebuild with `DECODE_TOKENS=4 python3 bench/benchmark.py --model-name Qwen/Qwen3.5-0.8B --prompt 'The capital of France is' --compare-tokens 4`
  - Correct: True
  - HuggingFace total decode: 1.1111 s
  - Target total decode: 0.1909 s
  - Speedup: 5.8204x
- **Bench:** `bash scripts/bench.sh iter-17`
  - Compiled: True
  - Correct: True under benchmark compare window, with all printed 32-token outputs matching HF
  - HuggingFace total decode: 7.7067 s
  - Target total decode: 4.3194 s
  - Speedup: 1.7842x
  - Correct detail: matched
- **Analysis:** New best retained runtime. Although the one-prompt smoke was slower, the full benchmark improved from about 4.38 s to 4.32 s, and strict printed token parity remains intact.
- **Next:** Consider precomputing RoPE inverse frequencies as constants to avoid repeated `powf`, or target the remaining serial linear-attention conv/gated norm sections carefully.

### Iter 18 — Constant-memory RoPE inverse frequencies

- **Hypothesis:** After RoPE was parallelized, every rotated pair still recomputed the same inverse frequency with `powf`. The 32 inverse frequencies are fixed for this model and can be loaded from constant memory instead.
- **Changes:** Added a `__constant__` 32-float RoPE inverse-frequency table and replaced runtime `powf(ROPE_THETA, ...)` with a table lookup in `apply_rope()`.
- **Smoke:** Clean extension rebuild with `DECODE_TOKENS=4 python3 bench/benchmark.py --model-name Qwen/Qwen3.5-0.8B --prompt 'The capital of France is' --compare-tokens 4`
  - Correct: True
  - HuggingFace total decode: 1.2681 s
  - Target total decode: 0.1883 s
  - Speedup: 6.7337x
- **Bench:** `bash scripts/bench.sh iter-18`
  - Compiled: True
  - Correct: True under benchmark compare window, with all printed 32-token outputs matching HF
  - HuggingFace total decode: 7.6367 s
  - Target total decode: 4.3146 s
  - Speedup: 1.7699x
  - Correct detail: matched
- **Analysis:** Small but measurable new best over Iter 17. Constant lookup avoids repeated transcendental power work without changing the token trajectory.
- **Next:** Re-profile or target serial linear-attention convolution/gated norm; be careful because earlier parallel rewrites in that area broke correctness.

### Iter 19 — Parallel linear-attention depthwise conv

- **Hypothesis:** The linear-attention depthwise convolution shift and 4-tap dot were serialized over all 6144 QKV channels. Each channel is independent, so distributing channels across the cooperative grid should remove a major scalar bottleneck while preserving the per-channel arithmetic order.
- **Changes:** Replaced the block0/thread0 loop over `LIN_QKV` convolution channels with a grid-parallel channel loop. Each thread owns independent channels, shifts that channel's 4-entry cache, performs the same 4-tap bf16-weight dot, applies SiLU, and writes `qkv[c]`.
- **Smoke:** Clean extension rebuild with `DECODE_TOKENS=4 python3 bench/benchmark.py --model-name Qwen/Qwen3.5-0.8B --prompt 'The capital of France is' --compare-tokens 4`
  - Correct: True
  - HuggingFace total decode: 1.1217 s
  - Target total decode: 0.0390 s
  - Speedup: 28.7412x
- **Bench:** `bash scripts/bench.sh iter-19`
  - Compiled: True
  - Correct: True under benchmark compare window, with all printed 32-token outputs matching HF
  - HuggingFace total decode: 7.8734 s
  - Target total decode: 0.8571 s
  - Speedup: 9.1865x
  - Correct detail: matched
- **Strict compare:** `python3 bench/benchmark.py --decode-tokens 32 --compare-tokens 32`
  - Correct: True
  - HuggingFace total decode: 7.6397 s
  - Target total decode: 0.8721 s
  - Speedup: 8.7598x
  - Correct detail: matched
- **Analysis:** Major retained speedup. The previous serial depthwise conv dominated the native path after the recurrent update and full-attention improvements; channel-parallel conv preserves token parity and cuts total target decode below 0.9 s.
- **Next:** Revisit the linear-attention gated RMSNorm with stricter smoke/32-token checks, or profile the new kernel to identify the next bottleneck.

### Iter 20 — Parallel linear gated RMSNorm

- **Hypothesis:** The linear-attention output gated RMSNorm was still serialized over 16 heads. Each head's norm is independent, so one block per head should remove another serial section while avoiding same-address races.
- **Changes:** Replaced the block0/thread0 head loop with `blockIdx.x < LIN_HEADS` ownership. Each owning block reduces one 128-wide head into shared memory, computes the RMS scale, applies the norm weight and SiLU gate over that head, then uses the existing `grid.sync()` before the output projection.
- **Smoke:** Clean extension rebuild with `DECODE_TOKENS=4 python3 bench/benchmark.py --model-name Qwen/Qwen3.5-0.8B --prompt 'The capital of France is' --compare-tokens 4`
  - Correct: True
  - HuggingFace total decode: 1.1262 s
  - Target total decode: 0.0291 s
  - Speedup: 38.6822x
- **Bench:** `bash scripts/bench.sh iter-20`
  - Compiled: True
  - Correct: True under benchmark compare window, with all printed 32-token outputs matching HF
  - HuggingFace total decode: 7.6020 s
  - Target total decode: 0.6407 s
  - Speedup: 11.8644x
  - Correct detail: matched
- **Strict compare:** `python3 bench/benchmark.py --decode-tokens 32 --compare-tokens 32`
  - Correct: True
  - HuggingFace total decode: 7.7924 s
  - Target total decode: 0.6325 s
  - Speedup: 12.3194x
  - Correct detail: matched
- **Analysis:** Retained. This retry is robust now that the full-attention norm race and linear conv serialization are fixed, and strict token parity holds through 32 generated tokens.
- **Next:** Re-profile the new fast path. Remaining candidates are reducing repeated scalar work in the recurrent update or improving LM-head/matvec weight access.

### Iter 21 — Fix partial reduction buffer sizing

- **Hypothesis:** After Iter 16 increased `GRID_BLOCKS` to 82, the LM-head partial reduction buffers in the adapter were still allocated with length 80. This is an out-of-bounds write risk even if it did not visibly fail. Increasing the buffers should preserve behavior and make larger-grid experiments safe.
- **Profile note:** `ncu` on Iter 20 showed 76 registers/thread and theoretical occupancy of 50%, but only 82 launched blocks. Larger grids may be viable, so the partial buffers need headroom first.
- **Changes:** Increased `partial_vals` and `partial_idxs` allocation in `solution/benchmark_adapter.py` from 80 to 256 entries.
- **Bench:** `bash scripts/bench.sh iter-21`
  - Compiled: True
  - Correct: True under benchmark compare window, with all printed 32-token outputs matching HF
  - HuggingFace total decode: 8.9435 s
  - Target total decode: 0.6415 s
  - Speedup: 13.9416x
  - Correct detail: matched
- **Analysis:** Safety fix retained. Runtime is unchanged relative to Iter 20 within noise, and the adapter no longer underallocates for the current 82-block launch.
- **Next:** Try increasing the cooperative grid to two or three resident waves, starting with 164 blocks.

### Iter 22 — Try 164 cooperative blocks

- **Hypothesis:** With Iter 20 reducing register pressure to 76 registers/thread, `ncu` reported theoretical capacity for more than one resident block per SM. Launching 164 cooperative blocks may improve achieved occupancy and hide synchronization stalls.
- **Changes:** Temporarily increased `GRID_BLOCKS` from 82 to 164.
- **Smoke:** Clean extension rebuild with `DECODE_TOKENS=4 python3 bench/benchmark.py --model-name Qwen/Qwen3.5-0.8B --prompt 'The capital of France is' --compare-tokens 4`
  - Correct: True
  - HuggingFace total decode: 1.1241 s
  - Target total decode: 0.0454 s
  - Speedup: 24.7508x
- **Bench:** `bash scripts/bench.sh iter-22`
  - Compiled: True
  - Correct: True under benchmark compare window, with all printed 32-token outputs matching HF
  - HuggingFace total decode: 7.7124 s
  - Target total decode: 0.9990 s
  - Speedup: 7.7202x
  - Correct detail: matched
- **Analysis:** Regressed sharply versus the retained 82-block result around 0.64 s. The extra cooperative-grid synchronization and more block-level reduction work outweighed any occupancy benefit, so the change was reverted.
- **Next:** Keep 82 blocks. Focus on reducing per-block work or synchronization count rather than increasing the number of participants.

### Iter 23 — Precompute linear recurrent beta/decay

- **Hypothesis:** The GatedDeltaNet recurrent update recomputed each head's `beta` and `decay` for every value column, including repeated `exp` and `softplus` work. Computing them once per head inside the existing post-conv synchronization window should reduce scalar math without adding a barrier.
- **Changes:** During the parallel conv phase, store one `beta` and one `decay` per linear-attention head in `mlp_gate` scratch. The recurrent update now reads those cached values instead of recomputing them per `(head, value_dim)` column.
- **Smoke:** Clean extension rebuild with `DECODE_TOKENS=4 python3 bench/benchmark.py --model-name Qwen/Qwen3.5-0.8B --prompt 'The capital of France is' --compare-tokens 4`
  - Correct: True
  - HuggingFace total decode: 1.1144 s
  - Target total decode: 0.0279 s
  - Speedup: 39.9468x
- **Bench:** `bash scripts/bench.sh iter-23`
  - Compiled: True
  - Correct: True under benchmark compare window, with all printed 32-token outputs matching HF
  - HuggingFace total decode: 7.5714 s
  - Target total decode: 0.6176 s
  - Speedup: 12.2598x
  - Correct detail: matched
- **Strict compare:** `python3 bench/benchmark.py --decode-tokens 32 --compare-tokens 32`
  - Correct: True
  - HuggingFace total decode: 7.6151 s
  - Target total decode: 0.6118 s
  - Speedup: 12.4460x
  - Correct detail: matched
- **Analysis:** Retained. This is a small but consistent improvement because it removes repeated transcendental work from the recurrent update without changing synchronization structure.
- **Next:** Similar precompute for q/k norm scales was previously slower when it added a barrier; it may be worth revisiting only if folded into the same existing post-conv barrier.

### Iter 24 — Reverted q/k in-place normalization

- **Hypothesis:** Recurrent q/k norm scales are still recomputed per value column. Normalizing q/k in-place once per head before the recurrent update might save repeated norm and scale multiplication work, even with one extra grid synchronization.
- **Changes:** Temporarily added a per-head block reduction to normalize q/k vectors in-place after convolution, then removed q/k scale computation from the recurrent column loop.
- **Smoke:** Clean extension rebuild with `DECODE_TOKENS=4 python3 bench/benchmark.py --model-name Qwen/Qwen3.5-0.8B --prompt 'The capital of France is' --compare-tokens 4`
  - Correct: False
  - Detail: prompt 0 token 0 changed from HF `11751` to megakernel `54087`
- **Bench:** `bash scripts/bench.sh iter-24`
  - Compiled: True
  - Correct: False
  - Detail: prompt 0 token 0 changed from HF `11751` to megakernel `12`
- **Restore Bench:** `bash scripts/bench.sh iter-24-restored`
  - Correct: True under benchmark compare window, with all printed 32-token outputs matching HF
  - HuggingFace total decode: 7.6873 s
  - Target total decode: 0.6263 s
  - Speedup: 12.2746x
- **Analysis:** Reverted. The changed q/k reduction order and in-place normalized representation were not numerically compatible with the current native path. The restored Iter 23 path remains correct and fast.
- **Next:** Avoid q/k norm reordering unless preserving the exact serial norm accumulation per column. Remaining viable work is likely around LM-head/matvec scheduling or small launch/reduction cleanup.

### Iter 25 — Reverted half-warp LM head rows

- **Hypothesis:** The LM head still scans a large vocabulary with one warp per vocab row. Using half a warp per row would let each block evaluate 16 vocab rows instead of 8 and reduce row-sweep count.
- **Changes:** Temporarily added a half-warp reduction helper and changed only the final LM-head argmax to use 16-lane row groups.
- **Smoke:** Clean extension rebuild with `DECODE_TOKENS=4 python3 bench/benchmark.py --model-name Qwen/Qwen3.5-0.8B --prompt 'The capital of France is' --compare-tokens 4`
  - Correct: True
  - HuggingFace total decode: 1.1014 s
  - Target total decode: 0.0337 s
  - Speedup: 32.6437x
- **Bench:** `bash scripts/bench.sh iter-25`
  - Compiled: True
  - Correct: True under benchmark compare window, with all printed 32-token outputs matching HF
  - HuggingFace total decode: 7.7051 s
  - Target total decode: 0.7684 s
  - Speedup: 10.0277x
  - Correct detail: matched
- **Analysis:** Reverted. Correctness held, but each row's dot product had twice as many per-lane iterations and the larger row concurrency did not compensate. The retained warp-per-row LM head is faster.
- **Next:** Keep LM head at one warp per row. Remaining optimization candidates need either better matvec memory access or carefully reducing recurrent q/k scale overhead without changing numerics.

### Iter 26 — 512-thread cooperative blocks

- **Hypothesis:** The retained kernel used 256 threads/block and 8 warp-per-row groups per block, while the luce reference uses wider blocks. Increasing to 512 threads/block gives 16 warp row groups per block for matvecs and LM-head rows, reducing row-sweep work without increasing the cooperative grid size.
- **Changes:** Added `THREADS_PER_BLOCK=512`, set `WARPS_PER_BLOCK=16`, launched the token kernel with 512 threads, and expanded all shared reduction arrays from fixed 256 entries to `THREADS_PER_BLOCK`.
- **Smoke:** Clean extension rebuild with `python3 bench/benchmark.py --decode-tokens 4 --compare-tokens 4 --prompt 'The capital of France is'`
  - Correct: True against luce reference
  - luce total decode: 0.0097 s
  - AutoMega total decode: 0.0215 s
  - Relative speed: 0.4539x luce
- **Bench:** `bash scripts/bench.sh iter-26`
  - Compiled: True
  - Correct: True against luce reference
  - luce total decode: 0.2282 s
  - AutoMega total decode: 0.5329 s
  - AutoMega decode: 180.13 tok/s
  - Relative speed: 0.4282x luce
  - Correct detail: matched
- **Analysis:** Retained. This is a clear improvement over the previous luce-reference baseline around 154 tok/s / 0.6230 s / 0.3666x luce. Wider blocks improved dense matvec and LM-head row scheduling enough to offset larger per-block reductions.
- **Next:** Re-profile the 512-thread kernel; remaining gap to luce is still large, likely in recurrent-state update strategy and dense projection organization.

### Iter 27 — Reverted 1024-thread cooperative blocks

- **Hypothesis:** Increasing from 512 to 1024 threads/block would double the warp row groups per cooperative block, reducing dense matvec and LM-head row-sweep work further.
- **Changes:** Temporarily changed `THREADS_PER_BLOCK` from 512 to 1024, leaving the 82-block cooperative grid unchanged.
- **Smoke:** Clean extension rebuild with `python3 bench/benchmark.py --decode-tokens 4 --compare-tokens 4 --prompt 'The capital of France is'`
  - Correct: True against luce reference
  - luce total decode: 0.0098 s
  - AutoMega total decode: 0.0233 s
  - AutoMega decode: 171.53 tok/s
  - Relative speed: 0.4188x luce
- **Bench:** `bash scripts/bench.sh iter-27`
  - Compiled: True
  - Correct: True against luce reference
  - luce total decode: 0.2278 s
  - AutoMega total decode: 0.5777 s
  - AutoMega decode: 166.18 tok/s
  - Relative speed: 0.3943x luce
  - Correct detail: matched
- **Restore Bench:** `bash scripts/bench.sh iter-27-restored`
  - Correct: True against luce reference
  - luce total decode: 0.2286 s
  - AutoMega total decode: 0.5314 s
  - AutoMega decode: 180.64 tok/s
  - Relative speed: 0.4302x luce
  - Correct detail: matched
- **Analysis:** Reverted. The wider block reduced row-sweep count but increased synchronization/reduction cost and likely lowered occupancy enough to regress decode throughput. The 512-thread version remains the best retained baseline.
- **Next:** Re-profile the retained 512-thread kernel and compare hot regions with luce before attempting further structural changes.

### Iter 28 — Reverted warp-cooperative DeltaNet recurrence

- **Profile:** `ncu --target-processes all --kernel-name qwen35_token_kernel --launch-count 1 --section SpeedOfLight --section LaunchStats --section Occupancy`
  - Kernel duration: 5.88 ms for one profiled decode token
  - Compute throughput: 17.43%
  - DRAM throughput: 28.97%
  - Registers/thread: 70
  - Achieved occupancy: 33.33%, one block wave per SM
- **Hypothesis:** The DeltaNet recurrence recomputes q/k norms for every value dimension and scans state serially per value. Assigning one block per head and using each warp to update several value columns should reduce repeated scalar work and mirror the luce recurrent strategy while preserving the current decay-before-kv math.
- **Changes:** Temporarily rewrote the recurrent update for blocks 0-15 to stage q/k/v in shared memory, normalize q/k once per head, compute `k dot q` once, and update state/value outputs warp-cooperatively.
- **Smoke:** Clean extension rebuild with `python3 bench/benchmark.py --decode-tokens 4 --compare-tokens 4 --prompt 'The capital of France is'`
  - Correct: True against luce reference
  - luce total decode: 0.0098 s
  - AutoMega total decode: 0.0218 s
  - AutoMega decode: 183.75 tok/s
  - Relative speed: 0.4504x luce
- **Bench:** `bash scripts/bench.sh iter-28`
  - Compiled: True
  - Correct: True against luce reference
  - luce total decode: 0.2281 s
  - AutoMega total decode: 0.5353 s
  - AutoMega decode: 179.33 tok/s
  - Relative speed: 0.4262x luce
  - Correct detail: matched
- **Restore Bench:** `bash scripts/bench.sh iter-28-restored`
  - Correct: True against luce reference
  - luce total decode: 0.2286 s
  - AutoMega total decode: 0.5293 s
  - AutoMega decode: 181.37 tok/s
  - Relative speed: 0.4318x luce
  - Correct detail: matched
- **Analysis:** Reverted. The structure is correct, but extra shared staging, block-local synchronization, and register pressure erased the recurrent-work reduction in the full benchmark. The restored 512-thread baseline remains faster.
- **Next:** Avoid another recurrence rewrite unless it also reduces global synchronization or activation format conversion. A narrower target is dense projection memory access and activation representation.

### Iter 29 — Vectorized bf16 matvec weight loads

- **Hypothesis:** Dense projections and LM-adjacent matvecs still issue scalar bf16 weight loads per lane. Loading eight bf16 weights per lane with one 128-bit global load should reduce instruction overhead and improve memory access efficiency without changing the model path.
- **Changes:** Added a `load_bf16x8` helper using a 128-bit global load and changed `matvec_grid` so each lane accumulates 8 contiguous bf16 weights against 8 float activations per loop step.
- **Smoke:** Clean extension rebuild with `python3 bench/benchmark.py --decode-tokens 4 --compare-tokens 4 --prompt 'The capital of France is'`
  - Correct: True against luce reference
  - luce total decode: 0.0099 s
  - AutoMega total decode: 0.0207 s
  - AutoMega decode: 193.22 tok/s
  - Relative speed: 0.4760x luce
- **Bench:** `bash scripts/bench.sh iter-29`
  - Compiled: True
  - Correct: True against luce reference
  - luce total decode: 0.2283 s
  - AutoMega total decode: 0.5101 s
  - AutoMega decode: 188.19 tok/s
  - Relative speed: 0.4475x luce
  - Correct detail: matched
- **HF verification:** `python3 bench/benchmark.py --reference-backend hf --decode-tokens 4 --compare-tokens 4 --prompt 'The capital of France is'`
  - Correct: True against HuggingFace
  - HuggingFace total decode: 0.2308 s
  - AutoMega total decode: 0.0207 s
  - AutoMega decode: 193.04 tok/s
  - Speedup: 11.1388x HF
  - Correct detail: matched
- **Analysis:** Retained. Official luce-reference throughput improved from the previous retained range around 180-181 tok/s to 188.19 tok/s. The accumulation order changed, but short HF verification still matches generated tokens.
- **Next:** With one iteration left in the requested 30-iteration budget, try applying the same 128-bit load pattern to the final LM-head scan, which still uses scalar bf16 loads.

<!-- Template — copy for each new iteration:

### Iter N — Short title

- **Hypothesis:** Why this change is expected to help
- **Changes:** What was modified
- **Bench:**
  - Compiled: True/False
  - Correct: True/False
  - Runtime: ___ ms (mean), ___ ~ ___ ms (min ~ max)
  - Speedup: ___x (mean), ___ ~ ___x (min ~ max)
- **Analysis:** Why it worked or failed
- **Next:** What to try next
-->

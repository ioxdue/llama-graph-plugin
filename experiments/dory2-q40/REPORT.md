# Dory 2.0 4B — Experimental `Q4_0` on Hexagon `HTP0`

Comparison of the baseline `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf` against an experimental requantized `Q4_0` variant (`NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_0-exp.gguf`) executed with `dory2.num_loops=int:1` on Windows 11 ARM64 (`Snapdragon X2 Elite`, `HTP0`: threads `10`, HVX `8`, HMX `1`, VTCM `8 MB`, power mode `burst`).

> **Status:** Experimental / opt-in only. Defaults in `scripts/install-to-hexagon.ps1` and `scripts/dl_dory2.py` intentionally remain on `Q4_K_M`.

## Executive Summary

Requantizing `Q4_K_M` → pure `Q4_0` (keeping `token_embd` at `q5_K` and loop/state weights in `bf16`) removes the 3 `iq3_xxs` CPU fallback tensors (`blk.5.attn_{q,k,v}.weight`), merges 1 HTP0 opbatch per decode token (`7 → 6`), shrinks the model by `348.50 MiB` (`-13.2%`), cuts HTP0 model memory by `532.61 MiB` (`-20.9%`), and speeds up unprofiled inference by **`+23.5%` prompt eval** (`485.10 → 599.30 t/s`) and **`+18.2%` decode** (`32.82 → 38.78 t/s`, `-4.68 ms/tok`).

Aggregate perplexity change against `Q4_K_M` is small (`PPL` ratio `1.0050 ± 0.0085`, mean KLD `0.0653`), and `--no-thinking` pass rate ties at `2/7`, though individual failures are noisier on `Q4_0-exp`.

## Reproduction Commands

```powershell
$RepoRoot = (Resolve-Path ".").Path
$ExpDir   = Join-Path $RepoRoot "experiments\dory2-q40"
$BuildDir = Join-Path $RepoRoot "wt-dory2\build-dl"
$Base     = Join-Path $env:USERPROFILE ".cache\llama-custom\models\NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf"
$Cand     = Join-Path $ExpDir "NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_0-exp.gguf"
$py       = "python" # Python 3.13 ARM64

# 1. Build llama-quantize and llama-perplexity in wt-dory2 (does not touch production binaries)
$cmake = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
$env:PATH = "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja;$env:PATH"
& $cmake --build $BuildDir --target llama-quantize llama-perplexity

# 2. Quantize experimental Q4_0 GGUF (leaves original untouched)
& (Join-Path $BuildDir "bin\llama-quantize.exe") `
  --allow-requantize --pure --token-embedding-type q5_K `
  --tensor-type "^(loop_cond_|loop_entry_|loop_exit_gate|loop_input_mix|state_update).*weight$=bf16" `
  $Base $Cand Q4_0 12

# 3. Diagnostic profile (-n 8, GGML_HEXAGON_VERBOSE=1, GGML_HEXAGON_PROFILE=1)
& $py (Join-Path $ExpDir "run_diag.py") --model $Base --label baseline_q4km --n-gen 8
& $py (Join-Path $ExpDir "run_diag.py") --model $Cand --label cand_q40 --n-gen 8

# 4. Unprofiled 5-rep benchmark (cache_prompt=False, max_tokens=512)
& $py (Join-Path $ExpDir "run_bench.py") --model $Base --label baseline_q4km_nocache --reps 5 --max-tokens 512 --warmup-tokens 32
& $py (Join-Path $ExpDir "run_bench.py") --model $Cand --label cand_q40_nocache --reps 5 --max-tokens 512 --warmup-tokens 32

# 5. Quality eval & KL divergence (CPU reference logits stored in base_logits.bin, gitignored)
& $py (Join-Path $ExpDir "run_quality.py") --model $Base --label baseline_q4km_nt --no-thinking
& $py (Join-Path $ExpDir "run_quality.py") --model $Cand --label cand_q40_nt --no-thinking
& $py (Join-Path $ExpDir "compare_qual.py") `
  --base (Join-Path $ExpDir "qual_baseline_q4km_nt.json") `
  --cand (Join-Path $ExpDir "qual_cand_q40_nt.json")
& (Join-Path $BuildDir "bin\llama-perplexity.exe") -m $Cand `
  -f (Join-Path $ExpDir "eval_corpus.txt") `
  -c 512 --chunks 10 -t 12 --override-kv dory2.num_loops=int:1 `
  --kl-divergence --kl-divergence-base (Join-Path $ExpDir "base_logits.bin")
```

All Python scripts default `--bin-dir` to `%USERPROFILE%\llama-cpp\llama-bin-plugin-arm64`, `--out-dir` to `experiments/dory2-q40`, `--port` to `18122`, and `--num-loops` to `1`.

## Results (2026-12-29)

### 1. Model & Buffer Layout

| Metric | Baseline (`Q4_K_M`) | Candidate (`Q4_0-exp`) | Delta |
|---|---:|---:|---:|
| File size (bytes) | `2,763,124,960` | `2,397,691,104` | `-365,433,856` (`-13.2%`) |
| File size (MiB) | `2,635.12` | `2,286.62` | `-348.50 MiB` (`-13.2%`) |
| `HTP0` model buffer (MiB) | `2,547.66` | `2,015.05` | `-532.61 MiB` (`-20.9%`) |
| `HTP0-HOST` model buffer (MiB) | `264.00` | `264.00` | `0` |
| `CPU` model buffer (MiB) | `5.74` | `0.00` | `-5.74 MiB` (eliminated) |
| `HTP0` self total (model+ctx+comp) | `2,904 MiB` (`2547+133+223`) | `2,372 MiB` (`2015+133+223`) | `-532 MiB` (`-18.3%`) |
| `Host` total (model+ctx+comp) | `295 MiB` (`269+0+26`) | `280 MiB` (`264+0+16`) | `-15 MiB` (`-5.1%`) |
| Tensor types | `f32: 306`, `q5_K: 196`, `q8_0: 190`, `q4_K: 47`, `iq4_xs: 24`, `bf16: 7`, `iq3_xxs: 3`, `q6_K: 1` | `f32: 306`, `q4_0: 460`, `bf16: 7`, `q5_K: 1` | All 460 mixed weights → `q4_0` |
| `rt-repack` count | `461` (`q8_0: 190`, `iq4_xs: 24`, `bf16: 4`) | `464` (`q4_0: 460`, `bf16: 4`) | `+3` |
| CPU fallback tensors | `3` (`blk.5.attn_{q,k,v}.weight`, `iq3_xxs`) | `0` | Eliminated |

### 2. Diagnostic HTP0 Profile (`-n 8`, `VERBOSE=1`, `PROFILE=1`)

Server flags: `-dev HTP0 -ngl 999 -fa on -ctk f16 -ctv f16 -t 4 -tb 4 --poll 0 --override-kv dory2.num_loops=int:1`.

| Metric | Baseline (`Q4_K_M`) | Candidate (`Q4_0-exp`) | Delta |
|---|---:|---:|---:|
| Profiled PP (`27` tok) | `72.50 t/s` (`372.4 ms`) | `85.85 t/s` (`314.5 ms`) | `+18.4%` |
| Profiled TG (`8` tok) | `25.24 t/s` (`39.62 ms/tok`) | `28.28 t/s` (`35.36 ms/tok`) | `+12.0%` |
| Total `OPBATCH`es | `84` | `72` | `-12` (`-1` per step) |
| Steady-state batches/tok (`7` repeats) | `7`: `[91, 108, 2, 2, 512, 512, 71]` | `6`: `[193, 2, 2, 512, 512, 53]` | CPU split `[91, 108]` merged |
| Median batch sum / tok | `27.27 ms` (`27,265 µs`) | `23.17 ms` (`23,169 µs`) | `-4.10 ms` (`-15.0%`) |
| Steady-state `MHz` | `2112.4–2170.8` | `2112.5–2166.6` | Unchanged |

Steady-state decode op breakdown (last `7` tokens):

| Op | Baseline (`ms/tok`) | Candidate (`ms/tok`) | Delta |
|---|---:|---:|---:|
| `MUL_MAT` | `14.869` | `8.161` | `-6.708` |
| `MUL_MAT_NX` | `2.828` | `5.784` | `+2.956` |
| `MUL_MAT+ADD` | `2.046` | `1.740` | `-0.306` |
| `MUL_MAT+RMS_NORM+MUL` | `1.057` | `0.895` | `-0.162` |
| **All matmul subtotal** | **`20.800`** | **`16.580`** | **`-4.220` (`-20.3%`)** |
| `GATED_DELTA_NET+CPY` | `2.899` | `2.873` | `-0.026` |
| `REPEAT` | `0.571` | `0.566` | `-0.005` |
| `ADD` | `0.395` | `0.387` | `-0.008` |
| `PAD` | `0.334` | `0.330` | `-0.004` |
| `MUL` | `0.293` | `0.288` | `-0.005` |
| **Total per-op sum** | **`27.009`** | **`22.680`** | **`-4.329` (`-16.0%`)** |

### 3. Unprofiled 5-Rep Benchmark (`cache_prompt=False`, `512` tok)

| Metric | Baseline (`Q4_K_M`, nocache) | Candidate (`Q4_0-exp`, nocache) | Delta |
|---|---:|---:|---:|
| Load time (`s`) | `6.842` | `5.698` | `-1.144 s` (`-16.7%`) |
| Peak RAM (`GB`) | `3.643` | `3.107` | `-0.536 GB` (`-14.7%`) |
| PP throughput median (`257` tok) | `485.10 t/s` (`482.39–495.62`) | `599.30 t/s` (`596.68–604.03`) | `+23.5%` |
| TG throughput median (`512` tok) | `32.818 t/s` (`31.929–32.935`, sd `0.424`) | `38.778 t/s` (`38.628–38.975`, sd `0.135`) | `+18.2%` |
| Latency / token median (`ms/tok`) | `30.471` (`30.363–31.319`) | `25.788` (`25.658–25.888`) | `-4.683 ms` (`-15.4%`) |
| Total gen time median (`ms`) | `16,102.05` | `13,607.31` | `-2,494.74 ms` (`-15.5%`) |
| `NPU` power median (`W`) | `4.582` | `4.870` | `+6.3%` |
| `CPU` power median (`W`, raw / net) | `10.452` / `8.683` | `9.841` / `7.910` | `-5.8%` / `-8.9%` |
| `MEMORY` power median (`W`) | `3.190` | `2.993` | `-6.2%` |
| `SOC` power median (`W`, raw / net) | `19.570` / `16.968` | `19.289` / `16.444` | `-1.4%` / `-3.1%` |
| `SYSTEM` power median (`W`, raw / net) | `39.743` / `30.474` | `37.081` / `30.256` | `-6.7%` / `-0.7%` |
| `NPU` energy / tok median (`mJ/tok`) | `146.89` | `132.07` | `-10.1%` |
| `SYSTEM` energy / tok raw median (`mJ/tok`) | `1,264.28` | `1,004.71` | `-20.5%` *(see caveat)* |
| Warnings / errors | `0` | `0` | Clean |

### 4. Quality Evaluation (7 Prompts, `dory2.num_loops=int:1`)

- **`--no-thinking` mode (`2/7` vs. `2/7`, zero repetition loops on either model):**
  - Passed on both: `Q1_instruction_following` (`34` vs. `32` tok; `32.62` → `39.08 t/s`) and `Q7_long_context_retrieval` (`2254` prompt tok, identical exact JSON output; `31.94` → `37.44 t/s`, `+17.2%`).
  - Failed on both, with noisier `Q4_0-exp` outputs:
    - `Q2_reasoning_arithmetic`: baseline stopped at `252` tok (`10:16, 140 km`); candidate erred on head start (`55 min`, `440 km`) and hit the `1024`-tok cap.
    - `Q3_reasoning_logic`: both picked `'Mixed'` then failed remaining box deductions.
    - `Q4_coding_python`: both mutated caller inner lists; candidate also sorted by `x[1]` instead of `x[0]`.
    - `Q5_coding_bugfix`: baseline emitted invalid JSON (extra `}`); candidate emitted valid JSON with nested duplicate `"json"` objects and omitted `"edit_file"`.
    - `Q6_structured_json`: both omitted outer `[...]`; baseline produced `5` objects, candidate produced `6` (with empty `old`/`new` on `read_file`).
- **Thinking-enabled mode (`0/7` vs. `1/7`):** candidate finished `Q1` in `505` tok (baseline hit `512`). All other `6/7` tasks on both models truncated inside `reasoning` at `1024` tok before emitting `content`, so the score reflects the token budget rather than reasoning accuracy.

### 5. Perplexity & KL Divergence (CPU `-t 12`, 10 chunks, `n_ctx=512`)

Measured on `eval_corpus.txt` (`30,515` chars / `605` lines combining `README.md`, `bench_dory2_energy.py`, and `src/models/dory2.cpp`) against `base_logits.bin` generated from `Q4_K_M`:

| Metric | Value |
|---|---:|
| Mean `PPL(Q4_0-exp)` | `4.747826 ± 0.255397` |
| Mean `PPL(Q4_K_M base)` | `4.724315 ± 0.257101` |
| `PPL(Q) / PPL(base)` | `1.004977 ± 0.008529` (`+0.023511 ± 0.040122`) |
| `ln(PPL(Q) / PPL(base))` | `0.004964 ± 0.008487` |
| `Cor(ln(PPL(Q)), ln(PPL(base)))` | `98.78%` |
| Mean / Median KLD | `0.065333 ± 0.002436` / `0.013575` |
| KLD p90 / p95 / p99 / p99.9 / max | `0.1811` / `0.2689` / `0.5600` / `1.2900` / `1.5432` |
| Same top-p token | `90.078 ± 0.592 %` |
| RMS Δp / Mean Δp | `7.425 ± 0.348 %` / `-0.803 ± 0.146 %` (min `-73.314%`, max `+67.778%`) |

## Caveats

1. **Double quantization:** `Q4_0-exp` was requantized from `Q4_K_M` (`--allow-requantize`), not from BF16/FP16 source weights.
2. **Idle power baseline shift:** `SYSTEM` idle baseline was `2.44 W` lower during `cand_q40_nocache` (`6.825 W` vs. `9.269 W`), inflating raw `SYSTEM mJ/tok` savings (`-20.5%`); net-above-idle `SYSTEM` power is nearly flat (`30.474 → 30.256 W`, `-0.7%`).
3. **Starting temperature:** `cand_q40_nocache` started warmer (max thermal zone excl. `TZ37`: `58.2 °C → 64.0 °C` vs. baseline `49.9 °C → 64.6 °C`).
4. **Loop count & backend parity:** All tests used `dory2.num_loops=int:1`; KLD compares `Q4_0-exp` vs. `Q4_K_M` on CPU, not BF16/FP16 on HTP0.
5. **Graph reallocs:** Both `nocache` runs logged linear same-size `graph reallocs` (`1, 6, 11, 16, 21, 26`, `0` changed-size) and zero runtime errors. The `FASTRPC_GET_DOMAINS query failed (0x6c), using static CDSP domains` line appears in both verbose diag logs and is benign.
6. **Cached baseline artifact:** An earlier `bench_baseline_q4km.json` run hit the prompt cache on reps 2–5 (`prompt_n=4`, median `pp_tps=53.29`); use `bench_baseline_q4km_nocache.json` for apples-to-apples comparison.

## Next Steps Before Promoting `Q4_0` to Default

- Quantize `Q4_0` directly from BF16/FP16 source weights with the same `--pure --token-embedding-type q5_K --tensor-type ...=bf16` flags and re-run KLD + quality checks.
- Test `dory2.num_loops > 1`.
- Re-run thinking-mode quality evaluation with a higher `max_tokens` budget (e.g., `2048–4096`) to avoid `1024`-token reasoning truncation.

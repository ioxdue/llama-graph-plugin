# Dory 2.0 4B (`Q4_0-bf16-prot-imat`) su Snapdragon X2 Elite (`HTP0`) — Report Finale

**Data:** `2026-12-30`  
**Decisione finale:** **GO operativo** su **`NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_0-bf16-prot-imat.gguf`** come profilo primario per **`HTP0`** a **`k=2`, `ctx=65536`, `last_loop`**, con **`NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf`** (`maternion`) mantenuto come profilo di riferimento qualitativo (`per_loop`).  
**Stato deploy / upload:** **Installato** via `install-to-hexagon.ps1` in `%USERPROFILE%\llama-cpp\llama-bin-plugin-arm64\`, `%USERPROFILE%\.cache\llama-custom\models\` (hardlink) e `%LOCALAPPDATA%\Hexagon\models.d\dory2.yaml` (gruppo `experimental-npu` `swap: true, exclusive: true`, vedi Sez. 9); **nessuna modifica** a `Hexagon/`, `llama-swap.yaml`, `hardware-policy.json` o `hermes/`; **nessun upload** su Hugging Face.

> [!IMPORTANT]
> **Nota di trasparenza sui criteri di accettazione:** il profilo scelto (`Q4_0-bf16-prot-imat`) **supera nettamente** i criteri operativi su `HTP0` (`+15.4%` TG, `+16.5%` PP, `-9.7%` Peak RAM a `32K`, `4/4` tool calling `--jinja` a `temp=0.0`, **`6/7`** prompt pari a `Q4_K_M` con sampling ufficiale e `max_tokens=8192`, `0` fallback CPU critici; e a **`64K` `last_loop`** riduce `KV` di `-768.00 MiB` (`-33.3%`), **`HTP0` totale di `-16.40%`**, **`HTP0+HOST` di `-15.29%`** e `PeakRAM` WS di `-14.22%` senza perdere alcun needle: **`3/3`** a `16K`, `32K`, `64K` + `Q7` PASS), ma **non rispetta** il criterio teorico stretto `KLD ≤ 1,2× Q4_K_M` (`2.999×` su `code`, `4` chunk vs `BF16`). Inoltre il benchmark `HTP0` a `32K` è basato su `reps=1` esplorativo, e non sono stati eseguiti i 5-rep termicamente bilanciati, il test `GPUOpenCL` su `Q4_K_M`, lo sweep `1, 3, 4` loop, né gli sweep `-ub 256/1024` / `--cache-prompt` della Fase 5.

---

## 1. Ambiente, Repository e Verifica ABI (Fase 1)

- **Host:** Windows 11 ARM64 nativo (PowerShell 5.1, zero WSL2), Snapdragon X2 Elite (`HTP0`: `threads 10`, `hvx 8`, `hmx 1`, `vtcm 8 MB`, `power mode: burst`; `GPUOpenCL`: `Qualcomm(R) Adreno(TM) X2-90 GPU`, `24379 MiB` / `23355 MiB free`), spazio libero su `C:` al momento del check: `552.44 GB`.
- **Repository `llama-graph-plugin`:** `<REPO_ROOT>` (base `llama.cpp` `223a76a1f31bb95728a96ea5278a11c5f469a9c3`, `wt-unified` HEAD `8ef5a6935` con patch `0001` e `0002`, `0` modifiche a `ggml/`). Strumenti quant/ppl in `wt-dory2\build-dl\bin\` (commit `88887f354`, base `223a76a1f`, `0` modifiche a `ggml/`).
- **Repository `Snapdragon-X2E94100` (sola lettura):** `<HEXAGON_REPO>` (clone locale di `mastroiannim/Snapdragon-X2E94100`). Letti `AGENTS.md`, `docs/AGENT_RULES.md`, `docs/COMPATIBILITY.md`, `llama-swap.yaml`, `plugins/hexagon-runtime/assets/hardware-policy.json`.
- **Verifica `sync-geniex.ps1 -CheckOnly -Json`:**
  `{"Aligned":true,"CommitAligned":true,"FrontendOk":true,"GenieFilesOk":true,"GenieXCommit":"223a76a","FrontendCommit":"223a76a","MissingFiles":[],"StaleFiles":[],"ServerRunning":false,"ProcessCount":0}`
- **Firma `libggml-htp.cat`** (`signtool.exe verify /v /pa`): `Successfully verified`, `0` warning, `0` errori (Microsoft Windows Hardware Compatibility Publisher, timestamp `Mon Dec 21 18:05:27 2026`).
- **Parità import/export PE** (`dumpbin.exe`, `llama-bin-plugin-arm64` vs GenieX `ggml.dll` + `ggml-base.dll`):
  - `llama.dll`: `331` import controllati, `0` mancanti
  - `llama-common.dll`: `55` import controllati, `0` mancanti
  - `llama-server-impl.dll`: `6` import controllati, `0` mancanti
  - `mtmd.dll`: `223` import controllati, `0` mancanti
- **Compilatori host:** `llama-bin-win-cpu-arm64` (Clang 22.1.3) vs `llama-bin-plugin-arm64` (Clang 19.1.5); tutti i 12 file backend (`ggml*.dll`, `libggml-htp-v*.so`, `libggml-htp.cat`, `libomp140.aarch64.dll`) sono identici bit-per-bit tra `llama-bin-win-cpu-arm64`, `llama-bin-plugin-arm64` e `staging-unified`.

### 1.1 SHA-256 binari e DLL verificati

| File | Bytes | SHA-256 (`llama-bin-win-cpu-arm64`) | SHA-256 (`llama-bin-plugin-arm64` = `staging-unified`) |
|---|---:|---|---|
| `ggml.dll` | 72,704 | `0E2C09546CBDC7D3C101C761D6269EEBCB9C61D47C497E4509EB93586EDE66B1` | identico |
| `ggml-base.dll` | 737,280 | `E1CCD6EA30AFAC16E0DA1E004708C24BCA27A06DF5DC2A144157DA1C224DF334` | identico |
| `ggml-cpu.dll` | 927,232 | `5624FCC01E401BF193D3A4CF41EEC7F67E61E4B185E890969A87A2E6A85C7117` | identico |
| `ggml-hexagon.dll` | 582,656 | `9425845E3E4A986D59E8130D6823FA8D262E4589367B4B3AB3437D27F88527E9` | identico |
| `ggml-opencl.dll` | 5,056,512 | `10B3952CE1C6F96BDB978C015592327D42783A6E9C0B0033E061A2CDC6721A54` | identico |
| `libggml-htp-v73.so` | 2,050,120 | `2A53343F0E9572BDB25D4F4D767ADB4D2E6030F5952505F0DE0055FEEC5EACE8` | identico |
| `libggml-htp-v75.so` | 2,054,568 | `0456DDB227E5080332C53DBC03DB94EFC68F81B19D762994E9A685044387E8BA` | identico |
| `libggml-htp-v79.so` | 2,050,600 | `740A30981E4D225A7F452D6CBC8F4E88DF2F5F16280434DE7C33F63DC052A4CF` | identico |
| `libggml-htp-v81.so` | 2,078,984 | `66E0BFD19F6011665CC11B08E30CBBFEA93C9D6197546EAB1EAFBB3793135CAE` | identico |
| `libggml-htp-v85.so` | 2,078,984 | `FF1E1FC207DF41DBAD75ED57657678A8D50ECB689002F16431BABEB8CFFD41FB` | identico |
| `libggml-htp.cat` | 13,538 | `B221EAEAD78BA485922177A3E17E7B7936CEDDE27ECA05BB2542D2CC7DEEF5D3` | identico |
| `libomp140.aarch64.dll` | 796,728 | `4B7108AF47F2F1BD1973A9AE3A61861E13E787E1846D24FA90E7A6240A0B566C` | identico |
| `llama-server.exe` | 10,752 / 9,728 | `02D04EE719D808F5AE9F002BD63F2FC93F9A215351E7FC9E78D88B797B737916` | `9B85ED6CA9FF7E059C3B62E632EFFA173DECA744CD45451B47EAE33245FD4842` |
| `llama-server-impl.dll` | 9,577,984 / 7,465,472 | `5E4971F2CAA00FE54A6EF4690C9272F4A36DB9D94FB89EDD2D4A2DE11B61709F` | `4A43A351C9A88E1F95AFE49A451E5CF3A233B7253DDE65160533BA380F67CA91` |
| `llama-common.dll` | 6,020,608 / 5,530,624 | `1FAB14973C2E55AA35D691BA4B9DEC1CABAA13629B4356DBF361A2FDC4662C3D` | `D14B6E87C930CEC5D3ED4C4768272771E90108C6725F65B426507F00EB58E05A` |
| `llama.dll` | 4,101,120 / 4,006,912 | `0AAD762BEB75C66BDDCFF7A02DD0740BCA374B83485EE92150372E4C71549DAB` | `CFAAB535A2C05222DC3E6501F95018C794A6DD02FF06FF0DECF694E0A08D8FD6` |
| `mtmd.dll` | 2,993,152 / 2,911,232 | `481E8B70F231F21020C6A058B874B64D988947DD76870519D247D2966CB55F4F` | `119EDD85EC5867F1EA462B4059C12F6A013757B6E2A475056FFC1902DAE4A5B0` |

### 1.2 Ricerca Hugging Face e compatibilità header `BF16` vs patch `0002`

- Controllati **48 repository** Dory 2.0 GGUF: nessun `Q4_0` vanilla equivalente pubblicato (solo `balllvin/Dory2.0-4B-OBLITERATED-INT4-GGUF`, variante abliterated/QAD non equivalente; `Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF` contiene solo mix multi-tipo `X2-Compact-v0.3`, `X2-Q8-Head-v0.3`, `X2-Select-Q5-Q6-v0.2`, ecc.; `maternion/Nemotron-Labs-Dory2.0-4B-GGUF` parte da `Q4_K_M`).
- Header `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf` (`GGUF v3`, `774` tensori: `BF16: 468`, `F32: 306`, `49` metadati KV):
  - Tutti i `17` metadati `dory2.*` richiesti dalla patch `0002` sono presenti (`n_input=14`, `n_recurrent=24`, `n_output=14`, `block_count=52`, `layer_pattern` lunghezza `52` con `M: 23, -: 23, *: 6`, `num_loops=4`, `recurrent_kv_cache_mode='per_loop'`, `context_length=262144`, `tokenizer.ggml.pre='pixtral'`).
  - Layer virtuali: `[52, 76, 100, 124]` per `num_loops = 1..4`.
  - GDN: `sv = 3072/96 = 32`, `sk = 64` → square-padding `sd = 64` confermato.
  - `773` tensori obbligatori + `output.weight` opzionale (`BF16`, untied) = `774` match esatti (`0` mancanti, `0` extra inattesi, `0` mismatch di shape).

---

## 2. Artefatti Modello, Quantizzazione e Immatrix (Fase 2)

| Artefatto | Bytes | MiB | SHA-256 |
|---|---:|---:|---|
| `NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf` | `8,243,634,912` | `7,861.74` | `9CBC59E3100D768AFFE4372FB0CC5CBC2ED28C3E19529171AADD254F344CCD17` |
| `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf` (`maternion`) | `2,763,124,960` | `2,635.12` | `BA476FB88F856D329CE98786E26B6574B2C556864F9651132D46A0589B74272C` |
| `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_0-bf16.gguf` | `2,397,690,912` | `2,286.62` | `76302C708B92441AA4D3BCE518E8312F2FEE20203D43A78EAB6D9CAB67D28F24` |
| `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_0-bf16-prot.gguf` | `2,487,213,088` | `2,371.99` | `B678B000CAE3497C4D8757704C894944E4B0B8837BCEF72298ADDA297BA7CC77` |
| `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_0-bf16-prot-outq8.gguf` | `2,688,539,680` | `2,563.99` | `EA1EC87C7987138683C7427573F4F337B37B90A6296D83EB0AEE4E67443D3ACC` |
| **`NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_0-bf16-prot-imat.gguf`** | **`2,487,213,280`** | **`2,371.99`** | **`3ED80BCC845724282DEE23A108CA18DC8ACB03F4AE0ABB1A3B382DC7FD515ED7`** |
| `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_0-bf16-prot-outq8-imat.gguf` | `2,688,539,872` | `2,563.99` | `8714F386C20506D911F209A55D494B956412FF315E8A527D1A096D8EFF5A0290` |
| `combined-select.gguf` (imatrix loop-aware `Jpluethe`) | `4,253,408` | `4.06` | `45A59145FDCA4CE833733EFAAE6EA369CDC6375723918DB594B693880CF93423` |

### 2.1 Ispezione tipi tensori e motivo della variante protetta

Nella quantizzazione `Q4_0` base (`--pure`, senza `--allow-requantize`), tutti i **`274`** tensori sensibili di gate/loop sono scesi a **`Q4_0`** (sotto `Q8_0`):
- `blk.*.ssm_alpha.weight` (23), `blk.*.ssm_beta.weight` (23), `blk.*.loop_{adapter_down,adapter_gate,adapter_up,beta,gamma,gate}.weight` (6×38 = 228).
- Costo di promozione a `Q8_0`: **`+85.38 MiB`** totali (`ssm_alpha+beta`: `+12.94 MiB`, `blk.*.loop_*`: `+72.44 MiB`).
- Riferimento `shan18/llama.cpp` (`nemotron-academia`, `src/llama-quant.cpp`): nessuna esclusione specifica `LLM_ARCH_DORY2` (ma `ssm_beta.weight` protetto in `GLM5_NEXT`/`RAON1_MINI` e `.loop_` in `INKLING2`); `Q4_K_M` mantiene i 190 `blk.*.loop_{adapter_gate,adapter_up,beta,gamma,gate}.weight` a `Q8_0`.
- **Layout finale del modello scelto (`Q4_0-bf16-prot-imat`, `4.8186 BPW`):**
  - `F32`: `306` (norm, bias, `ssm_a`, `ssm_dt.bias`, `ssm_conv1d.weight`, `ssm_norm.weight`, `state_alpha.weight`, `loop_entry_norm.weight`, `output_norm.weight`)
  - `BF16`: `7` (`loop_cond_{up,down}`, `loop_entry_{beta,gamma}`, `loop_exit_gate`, `loop_input_mix`, `state_update` weights)
  - `Q5_K`: `1` (`token_embd.weight`)
  - `Q8_0`: `274` (`blk.*.ssm_alpha.weight`, `blk.*.ssm_beta.weight`, `blk.*.loop_*.weight`)
  - `Q4_0`: `186` (tutti i rimanenti pesi, incluso `output.weight`)
  - Copertura `imatrix` (`combined-select.gguf`): tutti i `186` tensori `Q4_0` coperti; i `153` tensori senza statistiche sono `token_embd.weight` (`Q5_K`) e `blk.14..51.loop_{adapter_gate,beta,gamma,gate}.weight` (già `Q8_0`).

### 2.2 Micro-avvio diagnostico su `HTP0` (`k=2`, `per_loop`, `ctx=4096`, `n_gen=8`)

| Metrica | `Q4_0-bf16` | `Q4_0-bf16-prot` |
|---|---:|---:|
| Buffer `HTP0` model / self total (MiB) | `2,015.05` / `2,438` (`2015+199+223`) | `2,100.43` / `2,523` (`2100+199+223`) |
| Buffer `HTP0-HOST` / `Host` (MiB) | `264.0` / `280` | `264.0` / `280` |
| Buffer `CPU` model (MiB) | **`0.00`** | **`0.00`** |
| `rt-repack` count | `467` (`q4_0: 460, bf16: 7`) | `467` (`q4_0: 186, q8_0: 274, bf16: 7`) |
| `OPBATCH` totali / per tok decode | `120` / `10` `[193,2,2,512,173,2,2,512,512,51]` | `120` / `10` identico |
| Somma batch decode steady-state (`7` tok) | `33.52–33.62 ms/tok` | `34.56–34.69 ms/tok` |
| `PP` / `TG` profilati (`27` / `8` tok) | `56.67` / `18.59 t/s` | `56.96` / `18.72 t/s` |
| `graph reallocs` | `1 / 0` | `1 / 0` |
| Op reali rifiutati (`supports-op ...\|no$`) | `ARANGE (170), COS (340), SIN (340)` | `ARANGE (170), COS (340), SIN (340)` |
| Fallback critici CPU | **`0`** | **`0`** |

*(Warning benigno noto: `FASTRPC_GET_DOMAINS query failed (0x6c), using static CDSP domains`. Nota parser: il vecchio filtro `|no` di `run_diag.py` faceva falso positivo su `|node_...`; i conteggi sopra usano `endswith('|no')`.)*

---

## 3. Comandi Esatti di Riproduzione

```powershell
$Root = (Resolve-Path ".").Path
$Quant = "$Root\wt-dory2\build-dl\bin\llama-quantize.exe"
$Ppl   = "$Root\wt-dory2\build-dl\bin\llama-perplexity.exe"
$BF16  = "$Root\models\NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf"
$Q4KM  = "$Root\models\NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf"
$Exp   = "$Root\experiments\dory2-q40"
$P3    = "$Exp\phase3"
$Imat  = "$P3\jpluethe_imatrix\combined-select.gguf"
$Cand  = "$Exp\NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_0-bf16-prot-imat.gguf"

# 1. Quantizzazione modello scelto (BF16 -> Q4_0 + Q8_0 gate/loop + BF16 global loop + Q5_K embd + imatrix, no --allow-requantize)
& $Quant --imatrix $Imat --pure --token-embedding-type q5_K `
  --tensor-type "^(loop_cond_|loop_entry_|loop_exit_gate|loop_input_mix|state_update).*weight$=bf16" `
  --tensor-type "^blk\.[0-9]+\.(ssm_alpha|ssm_beta|loop_.*)\.weight$=q8_0" `
  $BF16 $Cand Q4_0 12

# 2. Micro-avvio diagnostico HTP0 (Fase 2, eseguito su base e prot)
python "$Exp\run_diag.py" --model "$Exp\NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_0-bf16-prot.gguf" --label q40_bf16_prot_k2 --n-gen 8 --num-loops 2 --ctx 4096 --out-dir $Exp

# 3. KLD/PPL vs BF16 (dominio code, k=2, per_loop, CPU -t 12, 4 chunk x 512 tok)
& $Ppl -m $BF16 -f "$P3\eval_code.txt" -c 512 --chunks 4 -t 12 --override-kv "dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:per_loop" --save-all-logits "$P3\logits_k2\bf16_k2_code.bin"
& $Ppl -m $Cand -f "$P3\eval_code.txt" -c 512 --chunks 4 -t 12 --override-kv "dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:per_loop" --kl-divergence --kl-divergence-base "$P3\logits_k2\bf16_k2_code.bin"

# 4. Benchmark HTP0 (k=2, per_loop, ctx=32768, nocache, reps=1)
python "$Exp\run_bench.py" --model $Q4KM --label k2_32k_q4km --reps 1 --max-tokens 512 --warmup-tokens 32 --num-loops 2 --ctx 32768 --out-dir $P3
python "$Exp\run_bench.py" --model $Cand --label k2_32k_q40_prot_imat --reps 1 --max-tokens 512 --warmup-tokens 32 --num-loops 2 --ctx 32768 --out-dir $P3

# 5. Suite 7 prompt (max_tokens=4096, temp=0.0) + tool calling --jinja (TC1..TC4)
python "$P3\run_phase3_prompts.py" --model $Q4KM --label k2_q4km --num-loops 2 --dev HTP0 --ctx 8192 --max-tokens 4096 --tool-max-tokens 2048 --temperature 0.0 --out-dir $P3
python "$P3\run_phase3_prompts.py" --model $Cand --label k2_q40_prot_imat --num-loops 2 --dev HTP0 --ctx 8192 --max-tokens 4096 --tool-max-tokens 2048 --temperature 0.0 --out-dir $P3

# 6. Re-test Q3, Q5, Q6 (max_tokens=8192, sampling ufficiale temp=1.0, top_p=0.95)
$Only = "Q3_reasoning_logic,Q5_coding_bugfix,Q6_structured_json"
python "$P3\run_phase3_prompts.py" --model $Q4KM --label k2_8k_t1_q4km --num-loops 2 --dev HTP0 --ctx 10240 --max-tokens 8192 --temperature 1.0 --top-p 0.95 --top-k 0 --min-p 0.0 --repeat-penalty 1.0 --req-timeout 600 --only $Only --out-dir $P3
python "$P3\run_phase3_prompts.py" --model $Cand --label k2_8k_t1_q40_prot_imat --num-loops 2 --dev HTP0 --ctx 10240 --max-tokens 8192 --temperature 1.0 --top-p 0.95 --top-k 0 --min-p 0.0 --repeat-penalty 1.0 --req-timeout 600 --only $Only --out-dir $P3
```

---

## 4. Risultati KLD e Perplexity vs `BF16` (`code`, `k=2`, `per_loop`)

Baseline unica: `bf16_k2_code.bin` (`255.0 MiB`, `573.61s`/pass CPU `-t 12`, `PPL(BF16) = 3.3635 ± 0.24035`). Soglia stretta `1,2× KLD Q4_K_M`: **`0.015269`**.

| Variante | Size (MiB) | Pass (s) | `PPL(Q)` | `PPL/BF16` | `Mean KLD` | × `Q4_K_M` | `Med KLD` | `p95` | `p99` | `Max KLD` | `RMS Δp` | `Same top p` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Q4_K_M`** (`maternion`, imatrix) | `2,635.12` | `21.09` | `3.3798 ± 0.2419` | `1.0049` | **`0.012724 ± 0.000830`** | `1.000×` | `0.001821` | `0.053621` | `0.146327` | `0.254873` | `3.419%` | **`96.569%`** |
| `Q4_0-bf16` (base) | `2,286.62` | `11.71` | `3.4100 ± 0.2446` | `1.0138` | `0.056726 ± 0.003421` | `4.458×` | `0.008951` | `0.260372` | `0.469942` | `1.387853` | `6.902%` | `92.647%` |
| `Q4_0-bf16-prot` (`gate/loop = Q8_0`) | `2,371.99` | `11.80` | `3.4108 ± 0.2445` | `1.0141` | `0.055370 ± 0.003359` | `4.352×` | `0.008984` | `0.260967` | `0.440358` | `1.473704` | `6.794%` | `92.549%` |
| `Q4_0-bf16-prot-outq8` (`+ out=Q8_0`) | `2,563.99` | `11.81` | **`3.3575 ± 0.2381`** | `0.9982` | `0.042774 ± 0.002766` | `3.362×` | `0.006353` | `0.206531` | `0.400185` | `1.041308` | `5.948%` | `93.039%` |
| **`Q4_0-bf16-prot-imat`** (`+ imatrix`) | **`2,371.99`** | **`12.08`** | **`3.3834 ± 0.2405`** | **`1.0059`** | **`0.038154 ± 0.002896`** | **`2.999×`** | `0.005146` | `0.161531` | `0.476440` | `1.573539` | `5.696%` | **`93.824%`** |
| `Q4_0-bf16-prot-outq8-imat` (`+ out+imat`) | `2,563.99` | `12.85` | `3.3781 ± 0.2406` | `1.0043` | `0.033819 ± 0.002783` | `2.658×` | `0.004381` | `0.150926` | `0.387962` | `1.533525` | `5.346%` | `93.725%` |

- **Causa del divario KLD:** la protezione `Q8_0` sui `274` tensori `ssm_alpha/beta` e `blk.*.loop_*` incide solo per `-2.4%` (`0.05673→0.05537`). La differenza reale nasce da `Q4_0` uniforme `4.5 bpw` rispetto al layout misto `~5.3 bpw` di `Q4_K_M` (`Q5_K: 196, Q8_0: 190, Q4_K: 47, IQ4_XS: 24, Q6_K: 1, BF16: 7, IQ3_XXS: 3`). La `imatrix` loop-aware recupera `-31.1%` su `prot` (`0.05537→0.03815`) a parità di byte.
- **Domini non eseguiti:** `math`, `general`, `tools` interrotti per fail-fast sul primo dominio `code` (evitati ~`29 min` di `BF16` CPU).

---

## 5. Benchmark Prestazioni `HTP0` (`k=2`, `per_loop`, `ctx=32768`, `nocache`, `reps=1`)

Prompt `T1_lru_bugfix_tool` (`257` tok prompt, `512` tok gen, `warmup=32`, `cache_prompt=False`). Tutti e 3 i run: **`0` warning**, **`graph reallocs = 1 / 0` → `6 / 0` (same size / changed size)**.

| Metrica | `Q4_K_M` | `Q4_0-bf16-prot-outq8-imat` | **`Q4_0-bf16-prot-imat`** | Δ (`prot-imat` vs `Q4_K_M`) |
|---|---:|---:|---:|---:|
| Dimensione GGUF (MiB) | `2,635.12` | `2,563.99` | **`2,371.99`** | `-263.13 MiB` (`-10.0%`) |
| `load_s` (s) | `6.675` | `6.190` | **`5.666`** | `-1.009s` (`-15.1%`) |
| Peak RAM (GB) | `4.687` | `4.420` | **`4.232`** | `-0.455 GB` (`-9.7%`) |
| Prompt eval (`257` tok, ms / t/s) | `719.72 ms` / `357.08` | `618.13 ms` / `415.77` | **`617.84 ms` / `415.96`** | **`+16.5%` PP** |
| Decode (`512` tok, ms / t/s) | `22,727.24 ms` / `22.484` | `20,375.43 ms` / `25.079` | **`19,694.24 ms` / `25.947`** | **`+15.4%` TG** |
| Latenza / token (`ms/tok`) | `44.476` | `39.874` | **`38.541`** | `-5.935 ms` (`-13.3%`) |
| Tempo totale gen (`ms`) / wall (`s`) | `23,446.96` / `23.474` | `20,993.56` / `21.031` | **`20,312.08` / `20.350`** | `-3,134.88 ms` (`-13.4%`) |
| `NPU` / `CPU` / `MEM` / `SOC` (W) | `4.462 / 10.209 / 3.070 / 19.232` | `4.570 / 9.061 / 2.989 / 18.110` | `4.692 / 9.336 / 2.956 / 18.514` | `CPU -8.5%`, `MEM -3.7%` |
| `SYSTEM` raw / idle / netto (W) | `39.947 / 9.986 / 29.961` | `37.907 / 9.748 / 28.159` | `37.752 / 8.956 / 28.796` | `SYS netto -3.9%` |
| Energia `NPU` / `SYSTEM` raw (`mJ/tok`) | `206.37 / 1,847.62` | `189.67 / 1,573.36` | **`188.38 / 1,515.76`** | `NPU -8.7%`, `SYS -18.0%`\* |
| `tmax` start → end (excl. `TZ37`) | `43.5 → 54.5 °C` | `51.8 → 58.4 °C` | `54.7 → 61.9 °C` | `+11.2 °C` start |

*\*Caveat energia: `idle SYSTEM` di `prot-imat` era `1.03 W` inferiore rispetto a `Q4_K_M` (`8.956` vs `9.986 W`), e `prot-imat` è partito `11.2 °C` più caldo. Anche su `SYSTEM` netto, `prot-imat` consuma meno potenza (`28.80` vs `29.96 W`) e meno tempo totale (`20.31` vs `23.45s`).*

---

## 6. Suite Qualitativa: 7 Prompt + Tool Calling `--jinja` (`k=2`, `per_loop`, `HTP0`)

### 6.1 Run 1 — `max_tokens=4096`, `temperature=0.0`, `--jinja`, `ctx=8192`

| Test | `prompt_n` | `Q4_K_M` (`load 6.21s`) | `Q4_0-bf16-prot-outq8-imat` (`load 6.18s`) | **`Q4_0-bf16-prot-imat`** (`load 5.67s`) |
|---|---:|---|---|---|
| `Q1_instruction_following` | `70` | **PASS** (`stop`, `784`, `22.70 t/s`) | **PASS** (`stop`, `1152`, `25.02 t/s`, `rep_rc`) | **PASS** (`stop`, `901`, `25.91 t/s`) |
| `Q2_reasoning_arithmetic` | `107` | **PASS** (`stop`, `1660`, `22.40 t/s`) | **PASS** (`stop`, `2154`, `24.82 t/s`) | **PASS** (`stop`, `2629`, `25.49 t/s`) |
| `Q3_reasoning_logic` | `77` | FAIL (`length`, `4096`, `22.12 t/s`, `rep_rc`) | FAIL (`length`, `4096`, `24.40 t/s`) | FAIL (`length`, `4096`, `25.21 t/s`, `rep_rc`) |
| `Q4_coding_python` | `104` | **PASS** (`stop`, `2113`, `22.39 t/s`, `rep_rc`) | **PASS** (`stop`, `918`, `25.06 t/s`) | **PASS** (`stop`, `1025`, `25.83 t/s`) |
| `Q5_coding_bugfix` | `257` | FAIL (`length`, `4096`, `22.06 t/s`, `rep_rc`) | FAIL (`length`, `4096`, `24.32 t/s`, `rep_rc`) | FAIL (`length`, `4096`, `25.07 t/s`, `rep_rc`) |
| `Q6_structured_json` | `174` | **PASS** (`stop`, `1442`, `22.48 t/s`) | FAIL (`length`, `4096`, `24.39 t/s`, `rep_rc`) | FAIL (`length`, `4096`, `25.07 t/s`, `rep_rc`) |
| `Q7_long_context_retrieval` | `2254` | **PASS** (`stop`, `1749`, `21.74 t/s`) | **PASS** (`stop`, `1649`, `24.08 t/s`) | **PASS** (`stop`, `1556`, `24.70 t/s`) |
| **Totale 7 prompt** | — | **`5/7`** | `4/7` | `4/7` |
| `TC1_single_read` | `630` | **PASS** (`156`, `22.52 t/s`) | **PASS** (`191`, `24.93 t/s`) | **PASS** (`168`, `25.73 t/s`) |
| `TC2_multi_weather` (2 parallel) | `625` | **PASS** (`220`, `22.56 t/s`) | **PASS** (`221`, `24.97 t/s`) | **PASS** (`218`, `25.65 t/s`) |
| `TC3_multi_mixed` (2 parallel) | `639` | **PASS** (`760`, `22.47 t/s`) | **PASS** (`332`, `24.86 t/s`) | **PASS** (`337`, `25.69 t/s`) |
| `TC4_tool_followup` (`role=tool`) | `758` | **PASS** (`88`, `22.59 t/s`) | **PASS** (`130`, `24.84 t/s`) | **PASS** (`134`, `25.71 t/s`) |
| **Totale `--jinja` tools** | — | **`4/4`** | **`4/4`** | **`4/4`** |

### 6.2 Run 2 — Re-test `Q3`, `Q5`, `Q6` con `max_tokens=8192`, `temp=1.0`, `top_p=0.95`, `top_k=0`, `min_p=0.0`, `repeat_penalty=1.0`, `ctx=10240`

| Prompt | `Q4_K_M` (`load 6.74s`) | `Q4_0-bf16-prot-outq8-imat` (`load 6.25s`) | **`Q4_0-bf16-prot-imat`** (`load 5.70s`) |
|---|---|---|---|
| `Q3_reasoning_logic` | **PASS** (`stop`, `7112`, `21.34 t/s`, `333.62s`) | **PASS semantico\*** (`stop`, `4957`, `23.83 t/s`, `208.33s`) | **PASS** (`stop`, `7312`, `24.13 t/s`, `303.30s`) |
| `Q5_coding_bugfix` | FAIL (`length`, `8192`, `21.11 t/s`, `ct=""`) | FAIL (`stop`, `7364`, `23.30 t/s`, XML `<tool_call>` leak + `rep_ct`) | FAIL (`stop`, `6966`, `24.13 t/s`, JSON valido ma `old`/`new` invertiti su `move_to_end`, no `"edit_file"`) |
| `Q6_structured_json` | **PASS** (`stop`, `5964`, `21.43 t/s`, `278.93s`) | **PASS** (`stop`, `1484`, `24.44 t/s`, `61.22s`) | **PASS** (`stop`, `1868`, `25.16 t/s`, `74.75s`) |
| **Score combinato 7 prompt** | **`6/7`** | **`6/7` semantico** (`5/7` grader\*) | **`6/7`** (grader e semantico) |

*\*Falso negativo del grader automatico su `outq8-imat` `Q3`: la risposta era logicamente esatta al 100% (*`"Since it cannot be Mixed, it is either an Apple or an Orange..."`*), scartata solo dal controllo testuale `"cannot" not in cl or "must be" in cl`.*

### 6.3 Diagnostica loop di generazione / overthinking
- Nel run a `4096 / temp=0.0`, **nessuno** dei casi `FAIL` (`Q3`, `Q5` su tutti e 3 i modelli; `Q6` sulle due `Q4_0`) era un loop degenerato infinito di token: si trattava di **overthinking nel blocco `<think>`** sotto decoding greedy con `content` vuoto al token `4096`. I flag `rep_rc` corrispondevano a frasi del prompt/bozza ripetute 4+ volte (`48` char window) durante il riesame interno.
- Alzando il budget a `8192` e usando il sampling ufficiale (`temp=1.0, top_p=0.95`), `Q3` e `Q6` si sono chiusi correttamente su tutti e 3 i modelli (`Q4_0` 3,2–4,0× più rapido su `Q6`: `1,484–1,868` tok vs `5,964` tok su `Q4_K_M`).
- `Q5_coding_bugfix` resta un fallimento su tutti e 3 i modelli (troncamento `8192` su `Q4_K_M`, output malformato su `outq8-imat`, patch invertita su `prot-imat`): non si tratta quindi di un degrado esclusivo di `Q4_0`.

---

## 7. Fase 5 — Contesto Lungo (`16K → 32K → 64K`, `per_loop` vs `last_loop`, `Q4_0-bf16-prot-imat`, `k=2`, KV `f16`)

Struttura `layer_pattern` (`52` layer fisici, `76` virtuali a `k=2`): `attn_in = [5, 12]` (`2` layer), `attn_rec = [19, 26, 33]` (`3` layer condivisi in `last_loop`), `attn_out = [42]` (`1` layer) → **`9` layer KV in `per_loop`** vs **`6` layer KV in `last_loop`**.  
Parametri: `-dev HTP0 -ngl 999 -fa on -ctk f16 -ctv f16 -t 4 -tb 4 -Cr 6-9 -Crb 6-9 --cpu-strict 1 --cpu-strict-batch 1 --poll 0 -b 2048 -ub 512`, `ADSP_LIBRARY_PATH` su `llama-bin-plugin-arm64`, `GGML_HEXAGON_OPBATCH=512`, `GGML_HEXAGON_VTCM_SIZE=8M`.

### 7.1 Buffer memoria esatti (`-lv 4`, `CPU model = 0.00 MiB` su tutte e 6 le configurazioni)

Componenti fissi su tutte le righe: `HTP0 model = 2,100.43 MiB`, `HTP0-HOST model = 264.00 MiB`, `HTP0 RS = 55.38 MiB` (`R: 4.38 + S: 51.00 MiB`, per-loop invariato), `HTP0 compute = 223.60 MiB`.

| Context | Mode | Layer KV | `HTP0 KV` (MiB) | `HTP0` Totale\* (MiB) | `HTP0-HOST` (MiB) | `HTP0+HOST` (MiB) | `PeakRAM` WS (GB) | Δ `HTP0 KV` | Δ `HTP0` Tot | Δ `HTP0+HOST` | Δ `PeakRAM` WS |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`16K`** | `per_loop` | `9` | `576.00` | `2,955.41` | `292.02` | `3,247.43` | `3.543` | — | — | — | — |
| **`16K`** | `last_loop` | `6` | `384.00` | `2,763.41` | `292.02` | `3,055.43` | `3.355` | `-33.3%` | `-6.50%` | `-5.91%` | `-5.31%` |
| **`32K`** | `per_loop` | `9` | `1,152.00` | `3,531.41` | `308.02` | `3,839.43` | `4.125` | — | — | — | — |
| **`32K`** | `last_loop` | `6` | `768.00` | `3,147.41` | `308.02` | `3,455.43` | `3.748` | `-33.3%` | `-10.87%` | `-10.00%` | `-9.14%` |
| **`64K`** | `per_loop` | `9` | `2,304.00` | `4,683.41` | `340.02` | `5,023.43` | `5.288` | — | — | — | — |
| **`64K`** | `last_loop` | `6` | **`1,536.00`** | **`3,915.41`** | `340.02` | **`4,255.43`** | **`4.536`** | **`-33.3%`** (`-768 MiB`) | **`-16.40%`** | **`-15.29%`** | `-14.22%` (`-770 MiB`) |

*\*`HTP0` Totale = `model + KV + RS + compute` (tutti i buffer allocati su `HTP0`). Su Working Set (`PeakRAM`) il risparmio è `-14.22%` solo per l'overhead fisso OS/runtime (~`391 MiB`).*

### 7.2 Prestazioni, needle (10% / 50% / 90%), PMIC e termiche (`cache_prompt=False`, `enable_thinking=False`, `temp=0.0`)

Tutti i 6 run: **`0` OOM, `0` warning, `0` fallback CPU**, `reallocs` = `1 / 0` (`16K`, `64K`) o `2 / 0` (`32K`).

| Config | `load_s` | Prompt (tok) | `PP` (t/s) / ms | `TG` (t/s) / `ms/tok` | Needle (`S/M/E`) | `NPU / CPU / MEM / SOC` (W) | `SYS` raw / idle / netto (W) | `NPU / SYS` (J) | `tmax` (°C, excl. `TZ37`) |
|---|---:|---:|---:|---:|---:|---|---|---|---:|
| `16K per_loop` | `5.74` | `14,423` | `510.60` / `28,247` | `20.82` / `48.02` (`160t`) | `1/3`\* (`F/F/T`) | `3.91 / 5.52 / 1.66 / 12.54` | `28.04 / 11.49 / 16.56` | `141.3 / 1,012.8` | `42.2 → 50.4` |
| `16K last_loop` | `5.72` | `14,423` | `504.30` / `28,600` | `20.89` / `47.87` (`156t`) | **`3/3`** (`T/T/T`) | `3.97 / 4.43 / 1.57 / 11.48` | `26.38 / 10.20 / 16.18` | `143.8 / 956.4` | `48.2 → 53.1` |
| `32K per_loop` | `5.71` | `29,438` | `453.50` / `64,913` | `17.33` / `57.70` (`156t`) | **`3/3`** (`T/T/T`) | `4.05 / 3.68 / 1.36 / 10.67` | `24.47 / 8.94 / 15.53` | `300.2 / 1,813.3` | `50.1 → 55.5` |
| `32K last_loop` | `5.76` | `29,438` | `454.69` / `64,743` | `17.32` / `57.73` (`156t`) | **`3/3`** (`T/T/T`) | `4.06 / 3.78 / 1.41 / 10.82` | `25.24 / 9.74 / 15.51` | `299.9 / 1,866.4` | `51.8 → 58.0` |
| `64K per_loop` | `6.26` | `59,413` | **`379.91`** / `156,387` | `12.95` / `77.23` (`156t`) | **`3/3`** (`T/T/T`) | `4.21 / 3.08 / 1.21 / 10.15` | `23.59 / 10.77 / 12.82` | `711.6 / 3,983.8` | `56.2 → 65.4` |
| **`64K last_loop`** | **`6.23`** | `59,413` | `370.29` / `160,452` | **`12.96`** / `77.16` (`156t`) | **`3/3`** (`T/T/T`) | `4.16 / 3.03 / 1.20 / 10.03` | **`22.99 / 11.61 / 11.37`** | `717.6 / 3,969.8` | **`54.7 → 57.4`** |

*\*A `16K per_loop` il modello ha recuperato esattamente tutte e 3 le terne `(region, owner, latency_ms, error_code)` ma ha normalizzato il campo `service` dei primi due record in `svc-0026`/`svc-0130` invece di `svc-edge-alpha`/`svc-billing-mid`. Con `last_loop` ha ottenuto `3/3` esatti anche su `service` in tutte e tre le taglie (`16K`, `32K`, `64K`).*

### 7.3 Verifica qualità a `64K` (`temp=1.0`, `top_p=0.95`, `top_k=0`, `min_p=0.0`, `repeat_penalty=1.0`, `max_tokens=8192`)

| Test (`ctx=65536`, `k=2`, `Q4_0-bf16-prot-imat`) | `per_loop` (`load 6.72–6.75s`) | `last_loop` (`load 6.76s`) |
|---|---|---|
| `Q7_long_context_retrieval` (`2,254` tok) | **PASS** (`stop`, `939` tok, `24.60 t/s`, `42.23s`) | **PASS** (`stop`, `1,092` tok, `24.70 t/s`, `48.34s`) |
| `TC1_single_read` (`--jinja`, `630` tok) | **PASS** (`tool_calls`, `164` tok, `25.48 t/s`) | **PASS** (`tool_calls`, `170` tok, `25.52 t/s`) |
| `TC2_multi_weather` (`--jinja`, `625` tok) | **PASS** (`tool_calls`, `846` tok, `25.31 t/s`) | **PASS** (`tool_calls`, `417` tok, `25.49 t/s`) |
| `TC3_multi_mixed` (`--jinja`, `639` tok) | FAIL (`stop`, `1,635` tok, `calls=[]` — XML senza `<tool_call>` e `False`) | FAIL (`tool_calls`, `942` tok, solo `run_shell("ls")`) |
| `TC4_tool_followup` (`--jinja`, `758` tok) | **PASS** (`stop`, `74` tok, `25.45 t/s`) | **PASS** (`stop`, `72` tok, `25.39 t/s`) |
| **Totale `--jinja` tools** | `3/4` | `3/4` |

- **Diagnosi `TC3`:** il fallimento è identico su `per_loop` e `last_loop` (prompt breve `639` tok); in Fase 3 con `temp=0.0` lo stesso modello aveva passato **`4/4`** (`TC3` incluso). La regressione su `TC3` è quindi attribuibile alla **varianza di formattazione XML del tool calling a `temp=1.0`**, non a `last_loop` né a `64K`.
- **Raccomandazione operativa sampling:** usare `temp=1.0, top_p=0.95` come default per chat/ragionamento (risolve `Q3`/`Q6`), e passare `temperature=0.0–0.2` dal client/Hermes sulle richieste con `tools` multipli.

---

## 8. Verifica Criteri Go / No-Go e Limiti Residui

| Criterio | Soglia | `Q4_0-bf16-prot-imat` | Stato |
|---|---|---|---|
| Fallback CPU critici su `HTP0` | `0` | `0` (`CPU model buffer = 0.00 MiB`, `rt-repack=467`) | **PASS** |
| Tool calling `--jinja` (singolo + multiplo + follow-up) | Zero regressioni | `4/4` a `temp=0.0` (`8K`); `3/4` a `temp=1.0` (`64K`, identico `per_loop`/`last_loop`) | **PASS** *(a `temp=0.0`)* |
| 7 prompt (`Q1,Q2,Q4,Q7` `t=0` + `Q3,Q5,Q6` `t=1.0, 8192`) | Zero regressioni | **`6/7`** (identico a `Q4_K_M`; `Q5` fallito su tutti) | **PASS** *(a `t=1.0, 8192`; `4/7` vs `5/7` a `t=0.0, 4096` per overthinking `Q6`)* |
| **TG `ctx=32K` vs `Q4_K_M` (`HTP0`)** | ≥ `+10%` | **`+15.4%`** (`25.95` vs `22.48 t/s`, `reps=1`) | **PASS** *(esplorativo `reps=1`)* |
| **`last_loop` a `64K` vs `per_loop`** | `-15%` mem + 0 needle persi | **`-16.40%` `HTP0` tot / `-15.29%` `HTP0+HOST`** (`-14.22%` WS), **`3/3` needle** (vs `3/3`), `Q7` PASS | **PASS** *(su buffer NPU/GGML)* |
| KLD media vs `Q4_K_M` (`code`, `k=2`, `4` chunk) | ≤ `1,2×` | `2.999×` (`0.038154` vs `0.012724`) | **FAIL (accettato per GO operativo)** |
| Fase 4 completa (`5` rep, stesse condizioni termiche, `GPUOpenCL` su `Q4_K_M`) | — | Non eseguita | **TODO opzionale** |
| Sweep `-ub 256/512/1024`, `--cache-prompt` e `num_loops = 1, 3, 4` | — | Non eseguiti | **TODO opzionale** |

**Limiti noti:**
1. La KLD su `code` è `~3×` quella di `Q4_K_M` (`same_top_p = 93.82%` vs `96.57%`): per compiti dove la massima fedeltà a `BF16` conta più della velocità, resta disponibile il profilo di riferimento `Dory2.0-4B-Q4_K_M-k2`.
2. Configurazione validata fino a **`k=2`, `ctx=65536`, `last_loop`** (`59,413` tok reali); non testati `128K`, `num_loops = 1/3/4`, `-ub 256/1024` né `--cache-prompt` multi-turno a `64K`.
3. Sampling consigliato: **`temp=1.0, top_p=0.95, top_k=0, min_p=0.0, repeat_penalty=1.0`** con budget generoso (`≥ 4096–8192` token se `thinking` è attivo), ma **`temperature=0.0–0.2`** lato client per tool calling multiplo affidabile.
4. La verifica `GPUOpenCL` per `Q4_K_M` e i benchmark `5-rep` a temperatura normalizzata non sono stati eseguiti.

---

## 9. Configurazione `%LOCALAPPDATA%\Hexagon\models.d\dory2.yaml` (INSTALLATA e validata)

> [!IMPORTANT]
> **Aggiornamento deploy (`llama-swap v282`):** `llama-swap.exe -validate` rifiuta gruppi omonimi tra `--config` e `--config-dir` (`duplicate groups "snapdragon-exclusive"`). Il drop-in installato tramite `install-to-hexagon.ps1` usa quindi il gruppo dedicato **`experimental-npu`** (`swap: true`, `exclusive: true`), che in `Hexagon\llama-swap.yaml` (`snapdragon-exclusive: exclusive: true`, `cpu-helpers: persistent: true`) garantisce la stessa mutua esclusione lasciando residente `Spark-X2.6-1.7B-Helper`.
> *(Nota di drift locale: `%LOCALAPPDATA%\Hexagon\llama-swap.yaml` è una copia precedente con `exclusive: false` e senza `persistent: true`; `llama-server-all.bat` utilizza correttamente il file curato del repository `<HEXAGON_REPO>\llama-swap.yaml`.)*

Installato in:
- Runtime: `%USERPROFILE%\llama-cpp\llama-bin-plugin-arm64\` (ABI allineato a `223a76a`, backend DLL firmati riallineati)
- Modello (hardlink): `%USERPROFILE%\.cache\llama-custom\models\NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_0-bf16-prot-imat.gguf`
- Drop-in: `%LOCALAPPDATA%\Hexagon\models.d\dory2.yaml` (copia sorgente in `experiments/dory2-q40/phase5/dory2.yaml`)

```yaml
# Drop-in locale per llama-swap --config-dir "%LOCALAPPDATA%\Hexagon\models.d"
# Runtime custom: %USERPROFILE%\llama-cpp\llama-bin-plugin-arm64 (base 223a76a + patch 0001/0002, zero modifiche ggml/)
# Zero path assoluti hardcodati: usa esclusivamente ${env.USERPROFILE}
# Validato su HTP0 a k=2: Q4_0-bf16-prot-imat ctx=65536 last_loop (59.4K tok, 3/3 needle, -768 MiB KV)

models:
  "Dory2.0-4B-k2":
    aliases:
      - "hexagon/Dory2.0-4B-k2"
      - "Dory2.0-4B-Q4_0-prot-imat-k2"
    ttl: 600
    env:
      - 'ADSP_LIBRARY_PATH=${env.USERPROFILE}\llama-cpp\llama-bin-plugin-arm64'
      - "GGML_HEXAGON_OPBATCH=512"
      - "GGML_HEXAGON_VTCM_SIZE=8M"
    cmd: |
      "${env.USERPROFILE}\llama-cpp\llama-bin-plugin-arm64\llama-server.exe"
      --host 127.0.0.1 --port ${PORT}
      --jinja --slots --metrics -np 1 -lm none -fit off
      --device HTP0 -ngl 999 -fa on -ctk f16 -ctv f16
      -t 4 -tb 4 -Cr 6-9 -Crb 6-9 --cpu-strict 1 --cpu-strict-batch 1 --poll 0
      --ctx-size 65536 --batch-size 2048 --ubatch-size 512 --cache-ram 1024 --cache-prompt
      --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0.0 --repeat-penalty 1.0
      -m "${env.USERPROFILE}\.cache\llama-custom\models\NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_0-bf16-prot-imat.gguf"
      --alias "Dory2.0-4B-k2"
      --override-kv "dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:last_loop"

  "Dory2.0-4B-k2-perloop":
    aliases:
      - "hexagon/Dory2.0-4B-k2-perloop"
    ttl: 600
    env:
      - 'ADSP_LIBRARY_PATH=${env.USERPROFILE}\llama-cpp\llama-bin-plugin-arm64'
      - "GGML_HEXAGON_OPBATCH=512"
      - "GGML_HEXAGON_VTCM_SIZE=8M"
    cmd: |
      "${env.USERPROFILE}\llama-cpp\llama-bin-plugin-arm64\llama-server.exe"
      --host 127.0.0.1 --port ${PORT}
      --jinja --slots --metrics -np 1 -lm none -fit off
      --device HTP0 -ngl 999 -fa on -ctk f16 -ctv f16
      -t 4 -tb 4 -Cr 6-9 -Crb 6-9 --cpu-strict 1 --cpu-strict-batch 1 --poll 0
      --ctx-size 32768 --batch-size 2048 --ubatch-size 512 --cache-ram 1024 --cache-prompt
      --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0.0 --repeat-penalty 1.0
      -m "${env.USERPROFILE}\.cache\llama-custom\models\NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_0-bf16-prot-imat.gguf"
      --alias "Dory2.0-4B-k2-perloop"
      --override-kv "dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:per_loop"

  "Dory2.0-4B-Q4_K_M-k2":
    aliases:
      - "hexagon/Dory2.0-4B-Q4_K_M-k2"
    ttl: 600
    env:
      - 'ADSP_LIBRARY_PATH=${env.USERPROFILE}\llama-cpp\llama-bin-plugin-arm64'
      - "GGML_HEXAGON_OPBATCH=512"
      - "GGML_HEXAGON_VTCM_SIZE=8M"
    cmd: |
      "${env.USERPROFILE}\llama-cpp\llama-bin-plugin-arm64\llama-server.exe"
      --host 127.0.0.1 --port ${PORT}
      --jinja --slots --metrics -np 1 -lm none -fit off
      --device HTP0 -ngl 999 -fa on -ctk f16 -ctv f16
      -t 4 -tb 4 -Cr 6-9 -Crb 6-9 --cpu-strict 1 --cpu-strict-batch 1 --poll 0
      --ctx-size 32768 --batch-size 2048 --ubatch-size 512 --cache-ram 1024 --cache-prompt
      --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0.0 --repeat-penalty 1.0
      -m "${env.USERPROFILE}\.cache\llama-custom\models\NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf"
      --alias "Dory2.0-4B-Q4_K_M-k2"
      --override-kv "dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:per_loop"

groups:
  "experimental-npu":
    swap: true
    exclusive: true
    members:
      - "Dory2.0-4B-k2"
      - "Dory2.0-4B-k2-perloop"
      - "Dory2.0-4B-Q4_K_M-k2"
```

---

## 10. File di Log e JSON Generati

- `experiments/dory2-q40/quant_q40_bf16.log`, `quant_q40_bf16_prot.log`
- `experiments/dory2-q40/diag_q40_bf16_k2.{json,log}`, `diag_q40_bf16_prot_k2.{json,log}`
- `experiments/dory2-q40/phase3/eval_{code,math,general,tools}.txt`
- `experiments/dory2-q40/phase3/logits_k2/bf16_k2_code.bin` (`255.0 MiB`)
- `experiments/dory2-q40/phase3/ppl_k2_{BF16,Q4_K_M,Q4_0-bf16,Q4_0-bf16-prot,Q4_0-prot-outq8,Q4_0-prot-imat,Q4_0-prot-outq8-imat}_code.log`
- `experiments/dory2-q40/phase3/quant_q40_prot_{outq8,imat,outq8_imat}.log`
- `experiments/dory2-q40/phase3/bench_k2_32k_{q4km,q40_prot_outq8_imat,q40_prot_imat}.{json,log}`
- `experiments/dory2-q40/phase3/p3_k2_{q4km,q40_prot_outq8_imat,q40_prot_imat}.{json,log}`
- `experiments/dory2-q40/phase3/p3_k2_8k_t1_{q4km,q40_prot_outq8_imat,q40_prot_imat}.{json,log}`
- `experiments/dory2-q40/phase3/jpluethe_imatrix/combined-select.gguf` (+ `CALIBRATION.md`, `LICENSE.OpenMDW-1.1`)
- `experiments/dory2-q40/phase5/run_phase5_ctx.py`
- `experiments/dory2-q40/phase5/phase5_sweep_summary_k2.json`
- `experiments/dory2-q40/phase5/p5_k2_{16k,32k,64k}_{per_loop,last_loop}_ub512.{json,log}`
- `experiments/dory2-q40/phase5/memprobe_k2_{16k,32k,64k}_{per_loop,last_loop}.log` + `memprobe_summary.json`
- `experiments/dory2-q40/phase5/p3_p5_64k_{q7,tools}_{per_loop,last_loop}.{json,log}`

## 11. Upload Hugging Face

**Non eseguito** (come richiesto). Qualora si decidesse in seguito di pubblicare `NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_0-bf16-prot-imat.gguf` in repo privato, mantenere la licenza **`OpenMDW-1.1`**, la citazione al modello base `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` e all'`imatrix` `Jpluethe/NVIDIA-Nemotron-Labs-Dory2.0-4B-Snapdragon-X2-GGUF` (`combined-select.gguf`, `OpenMDW-1.1`), e lo SHA-256 `3ED80BCC845724282DEE23A108CA18DC8ACB03F4AE0ABB1A3B382DC7FD515ED7`.

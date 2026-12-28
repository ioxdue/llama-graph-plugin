# llama-graph-plugin

Out-of-tree custom Transformer graph plugins and experimental architectures for **Windows 11 ARM64 (Snapdragon X2 Elite)** on top of GenieX's Microsoft-signed `ggml-hexagon.dll` / `ggml-opencl.dll` / `libggml-htp*` runtime (**zero changes to `ggml/`**).

## Layout

- `patches/`: Reproducible patch series on top of base commit `223a76a1f31bb95728a96ea5278a11c5f469a9c3`:
  - `0001-feat-llama-add-C-ABI-v1-out-of-tree-graph-plugin-hoo.patch`: C ABI v1 host hook (`--graph-plugin`, `--graph-plugin-args`).
  - `0002-feat-models-add-Dory-2.0-4B-with-square-padded-GDN-f.patch`: Native **NVIDIA Nemotron-Labs Dory 2.0 4B** with square-padded GDN (`64×32 → 64×64`) for native `HTP0` execution.
- `plugins/`: Out-of-tree DLL plugins (`passthrough_qwen4`, `looped_qwen4`).
- `scripts/`:
  - `install-to-hexagon.ps1`: ABI-checked publisher that installs a custom host runtime to `%USERPROFILE%\llama-cpp\<RuntimeName>\`, models to `%USERPROFILE%\.cache\llama-custom\models\`, and portable drop-ins to `%LOCALAPPDATA%\Hexagon\models.d\` (using only `${env.USERPROFILE}`).
  - `bench_agentic_energy.py`, `bench_dory2_energy.py`, `bench_looped_plugin.py`, `probe_energy.py`, `verify_plugins.py`, `inspect_gguf.py`, `dl_dory2.py`.

## Synergy with `Hexagon` (`Snapdragon-X2E94100`)

`Hexagon` stays clean and free of experimental paths or models; its launchers (`llama-server-all.bat`, `launch-hermes.ps1`) automatically pass `--config-dir "%LOCALAPPDATA%\Hexagon\models.d"` when present.

Publish the unified runtime (`staging-unified`) and Dory 2.0 drop-in:

```powershell
powershell -NoProfile -ExecutionPolicy Bypass -File .\scripts\install-to-hexagon.ps1 `
  -RuntimeDir .\staging-unified `
  -RuntimeName llama-bin-plugin-arm64 `
  -RefreshBackendDlls `
  -HardLinkModel
```

For future experiments, pass `-Preset custom -DropinFile <path> -RuntimeDir <dir> -RuntimeName <name>`.

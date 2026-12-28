<#
.SYNOPSIS
    Pubblica runtime custom, modelli GGUF e drop-in llama-swap in %USERPROFILE% / %LOCALAPPDATA%\Hexagon\models.d.

.DESCRIPTION
    Ponte portabile tra llama-graph-plugin (sperimentazione) e Hexagon/Snapdragon-X2E94100 (produzione):
    - verifica la compatibilita ABI controllando che il commit di llama-server.exe coincida con il runtime GenieX base;
    - installa il runtime in %USERPROFILE%\llama-cpp\<RuntimeName>\ (mai dentro llama-bin-win-cpu-arm64);
    - opzionalmente copia (o crea hardlink) il modello GGUF in %USERPROFILE%\.cache\llama-custom\models\;
    - genera/copia un drop-in YAML in %LOCALAPPDATA%\Hexagon\models.d\ usando solo ${env.USERPROFILE} (zero path hardcodati).
#>
[CmdletBinding()]
param(
    [string]$RuntimeDir = "",
    [string]$RuntimeName = "llama-bin-dory2-arm64",
    [string]$BaseRuntimeDir = (Join-Path $env:USERPROFILE "llama-cpp\llama-bin-win-cpu-arm64"),
    [string]$ModelPath = "",
    [string]$ModelRelDir = "",
    [ValidateSet("dory2", "custom")]
    [string]$Preset = "dory2",
    [string]$DropinFile = "",
    [string]$DropinName = "dory2.yaml",
    [string]$BaseSwapConfig = "",
    [switch]$RefreshBackendDlls,
    [switch]$HardLinkModel,
    [switch]$SkipAbiCheck
)

$ErrorActionPreference = "Stop"
$RepoRoot = Split-Path -Parent $PSScriptRoot

if ([string]::IsNullOrWhiteSpace($RuntimeDir)) {
    $RuntimeDir = Join-Path $RepoRoot "staging-dory2"
}
if ([string]::IsNullOrWhiteSpace($ModelPath) -and $Preset -eq "dory2") {
    $ModelPath = Join-Path $RepoRoot "models\NVIDIA-Nemotron-Labs-Dory2.0-4B-Q4_K_M.gguf"
}

function Get-LlamaCommit([string]$Dir, [switch]$AllowBaseManifest) {
    if ($AllowBaseManifest) {
        $manifest = Join-Path $Dir "hexagon-base-commit.txt"
        if (Test-Path -LiteralPath $manifest -PathType Leaf) {
            $c = (Get-Content -LiteralPath $manifest -Raw -Encoding UTF8).Trim().ToLowerInvariant()
            if ($c -match '^[0-9a-f]{7,40}$') { return $c }
        }
    }
    $exe = Join-Path $Dir "llama-server.exe"
    if (-not (Test-Path -LiteralPath $exe -PathType Leaf)) {
        throw "llama-server.exe non trovato in: $Dir"
    }
    $prevA = $env:ADSP_LIBRARY_PATH
    $prevEap = $ErrorActionPreference
    try {
        $env:ADSP_LIBRARY_PATH = $Dir
        $ErrorActionPreference = "Continue"
        $out = (& $exe --version 2>&1 | Out-String)
    } finally {
        $ErrorActionPreference = $prevEap
        $env:ADSP_LIBRARY_PATH = $prevA
    }
    $m = [regex]::Match($out, 'commit\s+([0-9a-f]{7,40})', [System.Text.RegularExpressions.RegexOptions]::IgnoreCase)
    if (-not $m.Success) {
        throw "Impossibile estrarre il commit da $exe --version:`n$out"
    }
    return $m.Groups[1].Value.ToLowerInvariant()
}

# 1. Guardia ABI tra runtime custom e runtime GenieX base
if (-not $SkipAbiCheck) {
    $baseCommit = Get-LlamaCommit -Dir $BaseRuntimeDir
    $customCommit = Get-LlamaCommit -Dir $RuntimeDir -AllowBaseManifest
    $minLen = [Math]::Min($baseCommit.Length, $customCommit.Length)
    if ($baseCommit.Substring(0, $minLen) -ne $customCommit.Substring(0, $minLen)) {
        throw "Mismatch ABI commit: base=$baseCommit ($BaseRuntimeDir) vs custom=$customCommit ($RuntimeDir). Ricompila o usa -SkipAbiCheck."
    }
    Write-Host "[OK] ABI commit allineato: base=$baseCommit custom=$customCommit" -ForegroundColor Green
} else {
    Write-Host "[WARN] Controllo ABI saltato (-SkipAbiCheck)." -ForegroundColor Yellow
}

# 2. Installazione runtime in %USERPROFILE%\llama-cpp\<RuntimeName>
$DestRuntime = Join-Path $env:USERPROFILE ("llama-cpp\" + $RuntimeName)
$BaseNorm = [IO.Path]::GetFullPath($BaseRuntimeDir).TrimEnd([IO.Path]::DirectorySeparatorChar)
$DestNorm = [IO.Path]::GetFullPath($DestRuntime).TrimEnd([IO.Path]::DirectorySeparatorChar)
if ($DestNorm.Equals($BaseNorm, [StringComparison]::OrdinalIgnoreCase)) {
    throw "Rifiutato: DestRuntime coincide con BaseRuntimeDir ($BaseRuntimeDir). sync-geniex.ps1 lo sovrascriverebbe."
}
if (-not (Test-Path -LiteralPath $DestRuntime -PathType Container)) {
    [void][IO.Directory]::CreateDirectory($DestRuntime)
}
Copy-Item -Path (Join-Path $RuntimeDir "*") -Destination $DestRuntime -Recurse -Force
if ($RefreshBackendDlls) {
    foreach ($pat in @("ggml.dll", "ggml-base.dll", "ggml-cpu*.dll", "ggml-hexagon.dll", "ggml-opencl.dll", "libggml-htp*", "libomp140.aarch64.dll")) {
        Get-ChildItem -Path (Join-Path $BaseRuntimeDir $pat) -File -ErrorAction SilentlyContinue |
            ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination (Join-Path $DestRuntime $_.Name) -Force }
    }
    Write-Host "[OK] Backend DLL firmati riallineati da $BaseRuntimeDir" -ForegroundColor Green
}
Write-Host "[OK] Runtime installato: $DestRuntime" -ForegroundColor Green

# 3. Installazione modello opzionale in %USERPROFILE%\.cache\llama-custom\models
$ModelFileName = ""
if (-not [string]::IsNullOrWhiteSpace($ModelPath)) {
    if (-not (Test-Path -LiteralPath $ModelPath -PathType Leaf)) {
        throw "Modello non trovato: $ModelPath"
    }
    $ModelFileName = Split-Path -Leaf $ModelPath
    $ModelsRoot = Join-Path $env:USERPROFILE ".cache\llama-custom\models"
    $DestModelDir = if ([string]::IsNullOrWhiteSpace($ModelRelDir)) { $ModelsRoot } else { Join-Path $ModelsRoot $ModelRelDir }
    if (-not (Test-Path -LiteralPath $DestModelDir -PathType Container)) {
        [void][IO.Directory]::CreateDirectory($DestModelDir)
    }
    $DestModelPath = Join-Path $DestModelDir $ModelFileName
    $srcFull = [IO.Path]::GetFullPath($ModelPath)
    $dstFull = [IO.Path]::GetFullPath($DestModelPath)
    if (-not $srcFull.Equals($dstFull, [StringComparison]::OrdinalIgnoreCase)) {
        if ($HardLinkModel) {
            if (Test-Path -LiteralPath $DestModelPath -PathType Leaf) {
                Remove-Item -LiteralPath $DestModelPath -Force
            }
            New-Item -ItemType HardLink -Path $DestModelPath -Target $ModelPath | Out-Null
            Write-Host "[OK] Modello collegato (hardlink): $DestModelPath" -ForegroundColor Green
        } else {
            Copy-Item -LiteralPath $ModelPath -Destination $DestModelPath -Force
            Write-Host "[OK] Modello copiato: $DestModelPath" -ForegroundColor Green
        }
    }
}

# 4. Scrittura drop-in portabile in %LOCALAPPDATA%\Hexagon\models.d
$ModelsD = Join-Path $env:LOCALAPPDATA "Hexagon\models.d"
if (-not (Test-Path -LiteralPath $ModelsD -PathType Container)) {
    [void][IO.Directory]::CreateDirectory($ModelsD)
}
$DropinDest = Join-Path $ModelsD $DropinName
$utf8NoBom = New-Object System.Text.UTF8Encoding($false)

if ($Preset -eq "custom") {
    if ([string]::IsNullOrWhiteSpace($DropinFile) -or -not (Test-Path -LiteralPath $DropinFile -PathType Leaf)) {
        throw "Per -Preset custom e' richiesto -DropinFile valido."
    }
    Copy-Item -LiteralPath $DropinFile -Destination $DropinDest -Force
} else {
    $relYamlPath = if ([string]::IsNullOrWhiteSpace($ModelRelDir)) { $ModelFileName } else { "$ModelRelDir\$ModelFileName" }
    $yaml = @"
# Generato da llama-graph-plugin\scripts\install-to-hexagon.ps1
# Drop-in locale per llama-swap --config-dir "%LOCALAPPDATA%\Hexagon\models.d" (zero path hardcodati)
models:
  "Dory2.0-4B-k1":
    aliases:
      - "hexagon/Dory2.0-4B-k1"
    ttl: 600
    env:
      - 'ADSP_LIBRARY_PATH=`${env.USERPROFILE}\llama-cpp\$RuntimeName'
      - "GGML_HEXAGON_OPBATCH=512"
      - "GGML_HEXAGON_VTCM_SIZE=8M"
    cmd: |
      "`${env.USERPROFILE}\llama-cpp\$RuntimeName\llama-server.exe"
      --host 127.0.0.1 --port `${PORT}
      --jinja --slots --metrics -np 1 -lm none -fit off
      --device HTP0 -ngl 999 -fa on -ctk f16 -ctv f16
      -t 4 -tb 4 -Cr 6-9 -Crb 6-9 --cpu-strict 1 --cpu-strict-batch 1 --poll 0
      --ctx-size 32768 --cache-ram 1024 --cache-prompt
      --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0.0 --repeat-penalty 1.0
      -m "`${env.USERPROFILE}\.cache\llama-custom\models\$relYamlPath"
      --alias "Dory2.0-4B-k1"
      --override-kv "dory2.num_loops=int:1,dory2.recurrent_kv_cache_mode=str:per_loop"

  "Dory2.0-4B-k2":
    aliases:
      - "hexagon/Dory2.0-4B-k2"
    ttl: 600
    env:
      - 'ADSP_LIBRARY_PATH=`${env.USERPROFILE}\llama-cpp\$RuntimeName'
      - "GGML_HEXAGON_OPBATCH=512"
      - "GGML_HEXAGON_VTCM_SIZE=8M"
    cmd: |
      "`${env.USERPROFILE}\llama-cpp\$RuntimeName\llama-server.exe"
      --host 127.0.0.1 --port `${PORT}
      --jinja --slots --metrics -np 1 -lm none -fit off
      --device HTP0 -ngl 999 -fa on -ctk f16 -ctv f16
      -t 4 -tb 4 -Cr 6-9 -Crb 6-9 --cpu-strict 1 --cpu-strict-batch 1 --poll 0
      --ctx-size 32768 --cache-ram 1024 --cache-prompt
      --temp 1.0 --top-p 0.95 --top-k 0 --min-p 0.0 --repeat-penalty 1.0
      -m "`${env.USERPROFILE}\.cache\llama-custom\models\$relYamlPath"
      --alias "Dory2.0-4B-k2"
      --override-kv "dory2.num_loops=int:2,dory2.recurrent_kv_cache_mode=str:per_loop"

groups:
  "experimental-npu":
    swap: true
    exclusive: true
    members:
      - "Dory2.0-4B-k1"
      - "Dory2.0-4B-k2"
"@
    [IO.File]::WriteAllText($DropinDest, $yaml.Replace("`r`n", "`n"), $utf8NoBom)
}
Write-Host "[OK] Drop-in scritto: $DropinDest" -ForegroundColor Green

# 5. Validazione opzionale con llama-swap.exe se presente
$SwapExe = Join-Path $env:LOCALAPPDATA "Hexagon\llama-swap.exe"
if ([string]::IsNullOrWhiteSpace($BaseSwapConfig)) {
    $candidate = Join-Path (Split-Path -Parent $RepoRoot) "Hexagon\llama-swap.yaml"
    if (Test-Path -LiteralPath $candidate -PathType Leaf) { $BaseSwapConfig = $candidate }
}
if ((Test-Path -LiteralPath $SwapExe -PathType Leaf) -and -not [string]::IsNullOrWhiteSpace($BaseSwapConfig)) {
    & $SwapExe -validate -config $BaseSwapConfig -config-dir $ModelsD
    if ($LASTEXITCODE -ne 0) {
        throw "Validazione llama-swap fallita (exit $LASTEXITCODE)."
    }
}

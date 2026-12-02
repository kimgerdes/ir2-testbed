# Whole GPU run of pair 19, unattended: setup, the reranker, then PopQA and ASQA in growing slices, results pushed after each step.
# From the testbed root: powershell -NoProfile -ExecutionPolicy Bypass -File pairs\19-self-rag\run_all.ps1
# Run it again to continue after any stop: finished steps are skipped. Logs in pairs\19-self-rag\logs\
# -UseActivePython: use the active environment (e.g. a new conda env) instead of .venv; a PyTorch already there is left as it is

param([switch]$UseActivePython)
$ErrorActionPreference = "Continue"
$pair = "pairs\19-self-rag"
$logs = (New-Item -ItemType Directory -Force "$pair\logs").FullName
$env:PYTHONUTF8 = "1"
$env:PYTHONUNBUFFERED = "1"
$env:TQDM_MININTERVAL = "60"
$env:TQDM_ASCII = " #"

function Log($msg) {
    $line = "$(Get-Date -Format 'ddd HH:mm')  $msg"
    Write-Host $line
    Add-Content "$logs\run_all.log" $line
}

function Run($name, $arguments, $dir = ".") {
    if (Select-String -Quiet "done    $name`$" "$logs\run_all.log" -ErrorAction SilentlyContinue) { return }
    Log "start   $name"
    $p = Start-Process $py -ArgumentList $arguments -WorkingDirectory $dir -NoNewWindow -PassThru `
        -RedirectStandardOutput "$logs\$name.out" -RedirectStandardError "$logs\$name.err"
    $null = $p.Handle
    while (-not $p.WaitForExit(60000)) {
        $last = Get-Content "$logs\$name.err" -Tail 1 -ErrorAction SilentlyContinue
        if ($last) { Write-Host "            $last" }
    }
    if ($p.ExitCode -eq 0) { Log "done    $name" } else { Log "FAILED  $name (exit $($p.ExitCode)), see $logs\$name.out and .err" }
    git -C $pair add -A 2>&1 | Out-Null
    git -C $pair commit -q -m "GPU run: $name" 2>&1 | Out-Null
    git -C $pair push -q 2>&1 | Out-Null
    if ($LASTEXITCODE -eq 0) { Log "pushed  $name" } else { Log "not pushed, results stay in $pair" }
}

# setup
Add-Type -Name Power -Namespace Win32 -MemberDefinition '[DllImport("kernel32.dll")] public static extern uint SetThreadExecutionState(uint flags);'
[Win32.Power]::SetThreadExecutionState([uint32]2147483649) | Out-Null

if (-not (git -C $pair config user.name)) { git -C $pair config user.name (Read-Host "Name for the result commits") }
if (-not (git -C $pair config user.email)) { git -C $pair config user.email (Read-Host "Email for the result commits") }

$hf = if ($env:HF_HOME) { $env:HF_HOME } else { "$HOME\.cache\huggingface" }
$free = (Get-PSDrive (Split-Path -Qualifier $hf).TrimEnd(":")).Free / 1GB
if ($free -lt 60) { Log ("warning: {0:N0} GB free for the models, about 60 GB needed" -f $free) }

$smi = nvidia-smi 2>$null | Out-String
if (-not $smi) { Log "nvidia-smi not found: install the NVIDIA driver"; exit 1 }
if ($UseActivePython) {
    $py = (Get-Command python).Source
    if (Test-Path "$(Split-Path $py)\envs") { Log "$py is conda's base environment: run 'conda activate selfrag' first"; exit 1 }
} else {
    if (-not (Test-Path .venv)) {
        Log "creating .venv"
        py -3.12 -m venv .venv 2>$null
        if (-not (Test-Path .venv)) { python -m venv .venv }
    }
    . .venv\Scripts\Activate.ps1
    $py = (Resolve-Path .venv\Scripts\python.exe).Path
    if ((& $py -c "import sys; print(sys.base_prefix)") -match "conda") {
        Log "warning: .venv uses Anaconda's Python, whose old C++ runtime often stops PyTorch from loading"
    }
}
Log "Python: $py"

& $py -c "import importlib.util, sys; sys.exit(0 if importlib.util.find_spec('torch') else 1)"
$hasTorch = $LASTEXITCODE -eq 0
& $py -c "import torch, sys; sys.exit(0 if torch.cuda.is_available() else 1)" 2>$null
if ($LASTEXITCODE -ne 0 -and -not ($UseActivePython -and $hasTorch)) {
    $cuda = [version][regex]::Match($smi, "CUDA Version: (\d+\.\d+)").Groups[1].Value
    $wheel = if ($cuda -ge [version]"12.8") { "cu128" } else { "cu126" }
    Log "installing PyTorch 2.11.0 $wheel (about 2.5 GB, a few silent minutes)"
    & $py -m pip uninstall -y -q torch 2>$null
    & $py -m pip install -q torch==2.11.0 --index-url "https://download.pytorch.org/whl/$wheel"
}
Log "installing packages (a few silent minutes)"
& $py -m pip install -q -r requirements.txt -r "$pair\requirements.txt"
$gpu = & $py -c "import torch; print(torch.cuda.get_device_name(0))"
if ($LASTEXITCODE -ne 0) {
    Log "PyTorch does not load or sees no GPU (error above). Fix: newest VC++ runtime, python.org Python 3.12 (not Anaconda), NVIDIA driver; then delete .venv and run again"
    exit 1
}
Log "GPU: $gpu. Each step writes to $logs; this window shows its latest progress line every minute."

# steps: the notebooks run in IPython (no Jupyter kernel) on the first N questions; each slice continues the previous one
function Notebook($name, $file, $n) {
    $env:N = $n
    Run $name "-m IPython --no-banner $file" $pair
}
Run "reranker-top20" "$pair\method.py"
Run "score-top20" "testbed.py score $pair\runs --method `"Self-RAG IsREL (llama2-7b 4-bit), BM25 top-20`" --pair 19-self-rag --against ce"
foreach ($n in 100, 200, 300) { Notebook "popqa-$n" reproduce.ipynb $n }
Notebook "asqa-100" asqa.ipynb 100
Run "examples" "$pair\demo\examples.py --models selfrag7b llama2"
foreach ($n in 200, 300) { Notebook "asqa-$n" asqa.ipynb $n }
foreach ($n in 400, 500, 600, 700, 800, 900, 1000, 1100, 1200, 1300, 1399) { Notebook "popqa-$n" reproduce.ipynb $n }
foreach ($n in 400, 500, 600, 700, 800, 900, 948) { Notebook "asqa-$n" asqa.ipynb $n }
Run "asqa-citations" "-m IPython --no-banner asqa_citations.ipynb" $pair
Run "ci" "$pair\ci.py"
Log "all steps finished"

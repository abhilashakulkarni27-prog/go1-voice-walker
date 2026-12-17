# Setup for Windows. Asks before it installs anything outside this folder.
#
#   powershell -ExecutionPolicy Bypass -File setup.ps1             ask about everything
#   powershell -ExecutionPolicy Bypass -File setup.ps1 -Yes        say yes to everything
#   ... -Voice y or -Voice n    answer the voice question in advance
#   ... -Llm y or -Llm n        answer the LLM question in advance
param([switch]$Yes, [string]$Voice = "", [string]$Llm = "")

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$LlmModel = "qwen3:8b"   # MODEL in src/robot_dog_1/agent.py

# True for yes. Just Enter means no.
function Ask([string]$Question, [string]$Answer = "") {
    if (-not $Answer -and $Yes) { $Answer = "y" }
    if (-not $Answer) { $Answer = Read-Host "$Question [y/N]" }
    return $Answer -match "^[Yy]"
}

function Step([string]$Text) { Write-Host "`n== $Text" }

# PowerShell does not stop by itself when a program fails
function Check([string]$What) {
    if ($LASTEXITCODE -ne 0) { Write-Host "$What failed."; exit 1 }
}

function Has([string]$Name) { return [bool](Get-Command $Name -ErrorAction SilentlyContinue) }

Step "uv (installs Python and the packages)"
$env:Path = "$env:USERPROFILE\.local\bin;$env:Path"   # where the uv installer puts it
if (-not (Has "uv")) {
    if (Ask "uv is not installed. Install it from https://astral.sh/uv?") {
        powershell -ExecutionPolicy Bypass -Command "irm https://astral.sh/uv/install.ps1 | iex"
        Check "Installing uv"
    } else {
        Write-Host "Install uv first: https://docs.astral.sh/uv/"
        exit 1
    }
}
uv --version

Step "Voice input (optional)"
$WantVoice = Ask "Do you want to talk to the robot? Installs Whisper and downloads its model, about 0.5 GB." $Voice

Step "Python packages (several GB because of CUDA)"
if ($WantVoice) { uv sync --extra voice } else { uv sync }
Check "uv sync"

Step "Trained walking policy"
uv run --no-sync scripts/download_weights.py
Check "The weights step"

if ($WantVoice) {
    Step "Whisper model"
    uv run --no-sync python -c "import whisper; from robot_dog_1.bench.voice import MODEL; whisper.load_model(MODEL, device='cpu')"
    Check "The Whisper download"
    Write-Host "Whisper is ready"
}

Step "Local LLM (optional)"
if (Ask "Set up the local LLM? Needs Ollama, and downloads $LlmModel, about 5 GB." $Llm) {
    if (-not (Has "ollama") -and (Has "winget")) {
        if (Ask "Ollama is not installed. Install it with winget?") {
            winget install --id Ollama.Ollama -e
            $env:Path = "$env:LOCALAPPDATA\Programs\Ollama;$env:Path"
        }
    }
    if (Has "ollama") {
        ollama pull $LlmModel
        if ($LASTEXITCODE -ne 0) { Write-Host "Could not download the model. Start Ollama, then run: ollama pull $LlmModel" }
    } else {
        Write-Host "Install Ollama from https://ollama.com/download, then run: ollama pull $LlmModel"
    }
}

Step "Check"
uv run --no-sync scripts/check_install.py
Check "The check"

Write-Host "`nDone. Start the test bench, then open http://127.0.0.1:8000`n"
Write-Host "    uv run scripts/bench.py"

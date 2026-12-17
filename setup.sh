#!/usr/bin/env bash
# Setup for Linux and macOS. Asks before it installs anything outside this folder.
#
#   ./setup.sh              ask about everything
#   ./setup.sh --yes        say yes to everything
#   ./setup.sh --no-voice   do not ask, leave voice input out (--voice: put it in)
#   ./setup.sh --no-llm     do not ask, leave Ollama and the LLM out (--llm: put them in)
set -euo pipefail
cd "$(dirname "$0")"

LLM_MODEL="qwen3:8b"   # MODEL in src/robot_dog_1/agent.py
yes="" voice="" llm=""
for arg in "$@"; do
    case "$arg" in
        --yes) yes=y ;;
        --voice) voice=y ;;
        --no-voice) voice=n ;;
        --llm) llm=y ;;
        --no-llm) llm=n ;;
        -h|--help) sed -n '2,7s/^# \{0,1\}//p' "$0"; exit 0 ;;
        *) echo "unknown option: $arg (see ./setup.sh --help)"; exit 1 ;;
    esac
done

# ask "question" "answer already given": true for yes. Just Enter means no.
ask() {
    local answer="${2:-$yes}"
    if [ -z "$answer" ]; then
        read -r -p "$1 [y/N] " answer || answer=n
    fi
    case "$answer" in [Yy]*) return 0 ;; *) return 1 ;; esac
}

step() { printf '\n== %s\n' "$1"; }

system="$(uname -s)"
if [ "$system" = "Darwin" ] && [ "$(uname -m)" != "arm64" ]; then
    echo "This needs a Mac with Apple silicon: PyTorch and MuJoCo have no Intel Mac version any more."
    exit 1
fi

step "uv (installs Python and the packages)"
export PATH="$HOME/.local/bin:$PATH"   # where the uv installer puts it
if ! command -v uv >/dev/null; then
    if ask "uv is not installed. Install it from https://astral.sh/uv?"; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
    else
        echo "Install uv first: https://docs.astral.sh/uv/"
        exit 1
    fi
fi
uv --version

step "Voice input (optional)"
extras=()
if ask "Do you want to talk to the robot? Installs Whisper and downloads its model, about 0.5 GB." "$voice"; then
    voice=y
    extras=(--extra voice)
else
    voice=n
fi

step "Python packages (several GB on Linux because of CUDA)"
uv sync ${extras[@]+"${extras[@]}"}

step "Trained walking policy"
uv run --no-sync scripts/download_weights.py

if [ "$voice" = y ]; then
    step "Whisper model"
    uv run --no-sync python -c "import whisper; from robot_dog_1.bench.voice import MODEL; whisper.load_model(MODEL, device='cpu')"
    echo "Whisper is ready"
fi

step "Local LLM (optional)"
if ask "Set up the local LLM? Needs Ollama, and downloads $LLM_MODEL, about 5 GB." "$llm"; then
    if ! command -v ollama >/dev/null; then
        if [ "$system" = "Linux" ]; then
            if ask "Ollama is not installed. Install it from https://ollama.com (asks for your password)?"; then
                curl -fsSL https://ollama.com/install.sh | sh
            fi
        elif command -v brew >/dev/null; then
            if ask "Ollama is not installed. Install it with Homebrew?"; then
                brew install ollama
                brew services start ollama
            fi
        fi
    fi
    if command -v ollama >/dev/null; then
        ollama pull "$LLM_MODEL" || echo "Could not download the model. Start Ollama, then run: ollama pull $LLM_MODEL"
    else
        echo "Install Ollama from https://ollama.com/download, then run: ollama pull $LLM_MODEL"
    fi
fi

step "Check"
uv run --no-sync scripts/check_install.py

cat <<'TEXT'

Done. Start the test bench, then open http://127.0.0.1:8000

    uv run scripts/bench.py
TEXT

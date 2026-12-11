# Runs the AI Trader watcher on this PC with the local Ollama model (free). Ollama and its models live on D:\Ollama.
# It only reads the bot's data (MongoDB) and writes ai_* records. It never starts or changes the trader.
$ErrorActionPreference = 'Stop'
$env:OLLAMA_MODELS = 'D:\Ollama\models'

try { Invoke-WebRequest http://127.0.0.1:11434/api/version -UseBasicParsing -TimeoutSec 3 | Out-Null }
catch {
    Start-Process -FilePath D:\Ollama\ollama.exe -ArgumentList 'serve' -WindowStyle Hidden `
        -RedirectStandardError D:\Ollama\serve.log -RedirectStandardOutput D:\Ollama\serve.out.log
    Start-Sleep 5
}

$env:AI_PROVIDER = 'ollama'
$env:AI_BASE_URL = 'http://127.0.0.1:11434'
$env:AI_MODEL_FAST = 'qwen3:8b'
$env:AI_MODEL_DEEP = 'qwen3:8b'
$env:AI_LIVE_MINUTES = '15'
$env:AI_CHAMPION = 'GOLDM C search best'
$env:PYTHONUNBUFFERED = '1'

Set-Location $PSScriptRoot
New-Item -ItemType Directory -Force "$PSScriptRoot\data\live" | Out-Null
cmd /c "python -m gold_bot.ai_watch loop >> data\live\ai_local.log 2>&1"

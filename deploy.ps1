# Build the frontend first:  cd frontend; npm run build
# Sends the code in this folder to the EC2 server and restarts the app.
#   .\deploy.ps1            code only
#   .\deploy.ps1 -WithEnv   code + your .env
# Never sent: .git, data\live, data\research, caches of this PC. Files the server wrote itself are kept.
# The server address and key file come from deploy.local.ps1 (git-ignored), with two lines:
#   $Ip = "1.2.3.4"
#   $Key = "C:\path\to\key.pem"
param([switch]$WithEnv)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if (-not (Test-Path .\deploy.local.ps1)) { throw "Create deploy.local.ps1 first (see the top of this file)." }
. .\deploy.local.ps1
$srv = "ubuntu@$Ip"
$tar = Join-Path $env:TEMP "gold_deploy.tgz"
& "$env:SystemRoot\System32\tar.exe" -czf $tar --exclude=__pycache__ app.py api.py live_runner.py requirements.txt .streamlit gold_bot frontend/dist data/strategies data/saved_settings
if ($LASTEXITCODE) { throw "packing failed" }
& scp -i $Key $tar "${srv}:/tmp/gold_deploy.tgz"
if ($LASTEXITCODE) { throw "upload failed" }
if ($WithEnv) {
    & scp -i $Key .env "${srv}:/home/ubuntu/gold/.env"
    if ($LASTEXITCODE) { throw ".env upload failed" }
}
& ssh -i $Key $srv "set -e; cd ~/gold; chmod 600 .env; tar xzf /tmp/gold_deploy.tgz; rm /tmp/gold_deploy.tgz; ~/.local/bin/uv pip install -q --python .venv/bin/python -r requirements.txt; sudo systemctl restart gold-api; sleep 8; systemctl is-active gold-api; curl -s -o /dev/null -w 'api %{http_code}\n' http://127.0.0.1:8000/api/me"
if ($LASTEXITCODE) { throw "server step failed (see above)" }
Remove-Item $tar

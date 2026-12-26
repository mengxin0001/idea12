#requires -Version 7
param([switch]$Rebuild)
$ErrorActionPreference = 'Stop'
conda activate idea12
if ($env:CONDA_DEFAULT_ENV -ne 'idea12') { throw '需要 idea12 独立环境' }
$env:PYTHONNOUSERSITE='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONUTF8='1'
$src=(Get-Item "$PSScriptRoot/../E011_*").FullName
function Invoke-IdeaVerification([string]$file, [string[]]$paramsList) {
    python -B $file @paramsList
    if ($LASTEXITCODE) { throw "复验失败 $file" }
}
Invoke-IdeaVerification "$PSScriptRoot/restore.py"
if ($Rebuild) {
    Invoke-IdeaVerification "$src/review.py" @('old')
    Invoke-IdeaVerification "$src/reaudit.py"
    Invoke-IdeaVerification "$src/statistics13.py"
    Invoke-IdeaVerification "$src/loss.py" @('boston','cambridge','merge')
}
Invoke-IdeaVerification "$src/post.py"
if ($Rebuild) {Invoke-IdeaVerification "$src/plots.py"}
Invoke-IdeaVerification "$src/finalcheck.py"

# Build one program if needed, then run it (Windows PowerShell):
#   .\run.ps1 mlp/mlp --hidden 64 64
#   .\run.ps1 checks                    every module's check, in learning order
#   .\run.ps1 checks rag agents        just some modules
param([Parameter(Mandatory = $true)][string]$Name, [Parameter(ValueFromRemainingArguments = $true)][string[]]$Rest)
Set-Location $PSScriptRoot
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$Name = $Name -replace '\\', '/' -replace '\.cpp$', ''
function Build([string[]]$Targets) {
    if (-not (Test-Path build/CMakeCache.txt)) { cmake -B build -DCMAKE_BUILD_TYPE=Release | Out-Null }
    $log = cmake --build build --config Release --parallel --target $Targets 2>&1
    if ($LASTEXITCODE -ne 0) { $log; exit 1 }
}
if ($Name -eq 'checks') {
    $Targets = @('checks')
    if ($Rest) {
        $Targets = @('tools.run_checks')
        foreach ($Module in $Rest) {
            if ($Module -eq 'docs') { $Targets += 'tools.docs_check' }
            elseif (Test-Path $Module) { $Targets += "checks.$Module" }
        }
    }
    Build $Targets
    & ./build/tools/run_checks.exe @Rest
    exit $LASTEXITCODE
}
if (-not (Test-Path "$Name.cpp")) { Write-Error "no program $Name (expected the file $Name.cpp)"; exit 1 }
if (-not (Test-Path "build/$Name.exe")) { cmake -B build | Out-Null }
Build @($Name -replace '/', '.')
& "./build/$Name.exe" @Rest
exit $LASTEXITCODE

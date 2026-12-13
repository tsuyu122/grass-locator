# Takes a set of screenshots by launching a development Minecraft client (offline, separate from your worlds).
#   tools\capture.ps1 dev -Seed 1 [-Mc 1.21.1]
param([Parameter(Mandatory)][string]$Set, [int]$Seed = 1, [string]$Mc = '1.21.1')

$root = Split-Path $PSScriptRoot -Parent
if (-not $env:JAVA_HOME -or -not (Test-Path "$env:JAVA_HOME\bin\javac.exe")) {
    $env:JAVA_HOME = "$env:APPDATA\.minecraft\runtime\java-runtime-delta\windows\java-runtime-delta"
}
python "$root\tools\make_jobs.py" $Set --seed $Seed

$run = "$root\capture-mod\run"
New-Item -ItemType Directory -Force $run | Out-Null
if (-not (Test-Path "$run\options.txt")) {
    "onboardAccessibility:false`nskipMultiplayerWarning:true`ntutorialStep:none`npauseOnLostFocus:false`nsoundCategory_master:0.0`nnarrator:0" |
        Set-Content "$run\options.txt" -Encoding ascii
}

$jobs = "$root\data\$Set.jobs.json" -replace '\\', '/'
Push-Location "$root\capture-mod"
try {
    & .\gradlew.bat runClient "-Pmc=$Mc" "-Pjobs=$jobs" --console=plain |
        Select-String -Pattern 'grasscapture\]|Exception|BUILD|Caused by'
} finally {
    Pop-Location
}

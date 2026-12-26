$ErrorActionPreference='Stop'
& (Join-Path $PSScriptRoot 'build.ps1')
node (Join-Path $PSScriptRoot 'charts.js')
if($LASTEXITCODE -ne 0){throw 'Chart packaging failed'}
& (Join-Path $PSScriptRoot 'render.ps1')
& (Join-Path $PSScriptRoot 'normalize_zip.ps1')

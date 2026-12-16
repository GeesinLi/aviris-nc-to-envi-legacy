param([string]$Python = 'python', [string]$Destination = '')
$ErrorActionPreference = 'Stop'
$src = $PSScriptRoot
$root = if ((Split-Path -Leaf $src) -eq 'source') { Split-Path -Parent $src } else { $src }
$release = Join-Path $root 'programs'
if ($Destination) { $release = $Destination }
$work = Join-Path ([IO.Path]::GetTempPath()) ('aviris_build_' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $work, $release -Force | Out-Null
$runtimeBin = & $Python -c "import sys,pathlib; print(pathlib.Path(sys.base_prefix)/'Library'/'bin')"
if (Test-Path -LiteralPath $runtimeBin -PathType Container) { $env:Path = $runtimeBin + ';' + $env:Path }
$shared = @('--noconfirm','--clean','--windowed','--noupx','--specpath',$work)
& $Python -m PyInstaller @shared --onedir --name 'AVIRIS-ENVI' --distpath $release --workpath (Join-Path $work 'onedir') (Join-Path $src 'app.py')
if ($LASTEXITCODE) { throw "Folder build failed: $LASTEXITCODE" }

& $Python -B (Join-Path $src 'package_release.py') (Join-Path $release 'AVIRIS-ENVI')
if ($LASTEXITCODE) { throw "Runtime notices failed: $LASTEXITCODE" }

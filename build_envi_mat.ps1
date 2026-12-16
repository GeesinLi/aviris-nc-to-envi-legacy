param([string]$Python = 'python', [string]$Destination = '')
$ErrorActionPreference = 'Stop'
$source = $PSScriptRoot
$root = if ((Split-Path -Leaf $source) -eq 'source') { Split-Path -Parent $source } else { $source }
$programs = Join-Path $root 'programs'
if ($Destination) { $programs = $Destination }
$work = Join-Path ([IO.Path]::GetTempPath()) ('envi_mat_build_' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $programs, $work -Force | Out-Null
$runtimeBin = & $Python -c "import sys,pathlib; print(pathlib.Path(sys.base_prefix)/'Library'/'bin')"
if (Test-Path -LiteralPath $runtimeBin -PathType Container) { $env:Path = $runtimeBin + ';' + $env:Path }
& $Python -m PyInstaller --noconfirm --clean --windowed --collect-all rasterio --onedir --noupx --name ENVI-to-MAT --distpath $programs --workpath $work --specpath $work (Join-Path $source 'envi_to_mat.py')
if ($LASTEXITCODE -ne 0) { throw "ENVI-to-MAT build failed: $LASTEXITCODE" }

& $Python -B (Join-Path $source 'package_release.py') (Join-Path $programs 'ENVI-to-MAT')
if ($LASTEXITCODE) { throw "Runtime notices failed: $LASTEXITCODE" }


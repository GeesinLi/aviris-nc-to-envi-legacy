"""Add runtime notices to the single Windows application folder."""
from importlib.metadata import distribution
from pathlib import Path
import json
import shutil
import sys


source = Path(__file__).resolve().parent
release = source.parent
folder = Path(sys.argv[1]) if len(sys.argv) > 1 else release / "AVIRIS-ENVI"
notices = folder / "licenses"
notices.mkdir(exist_ok=True)
for name in ("README.md","LICENSE"):
    shutil.copy2(source / name, folder / name)
packages = ["numpy", "PyInstaller", "certifi", "setuptools"]
packages += (["scipy", "pillow", "rasterio", "affine", "attrs", "click", "click-plugins", "cligj", "pyparsing"]
             if folder.name == "ENVI-to-MAT" else ["h5py", "pyproj"])
for name in packages:
    dist = distribution(name)
    for posix in dist.files or ():
        parts = posix.parts
        if not any(part.lower().endswith(".dist-info") for part in parts):
            continue
        if not any(word in posix.name.lower() for word in ("license","copying","notice")):
            continue
        rel = next(i for i,p in enumerate(parts) if p.lower().endswith(".dist-info"))
        target = notices.joinpath(name,*parts[rel+1:])
        target.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(dist.locate_file(posix),target)
python_root = Path(sys.base_prefix)
for name in ("LICENSE_PYTHON.txt","LICENSE.txt","LICENSE"):
    p=python_root / name
    if p.is_file():
        shutil.copy2(p,notices/("python-"+name))
        break
for meta in (python_root/"conda-meta").glob("*.json"):
    m=json.loads(meta.read_text(encoding="utf-8"))
    if m["name"] not in {"tk","libffi","liblzma","openssl","libexpat","sqlite","bzip2","zlib","libzlib",
                         "ucrt","vc14_runtime","vs2015_runtime"}:
        continue
    link=m.get("link",{}).get("source")
    if not link:
        continue
    lic=Path(link)/"info/licenses"
    for p in lic.rglob("*"):
        if p.is_file():
            target=notices/m["name"]/p.relative_to(lic)
            target.parent.mkdir(parents=True,exist_ok=True)
            shutil.copy2(p,target)
(notices/"NOTICE.txt").write_text(
    "The application is released under the MIT License. The Python runtime and its libraries "
    "are distributed under their respective licenses in this directory. The outputs "
    "were built with PyInstaller, which has a bootloader exception for packaged applications. "
    "ENVI and QUAC are external software, and are not included. Microsoft runtime files "
    "remain governed by Microsoft's redistributable terms.\n",
    encoding="utf-8")


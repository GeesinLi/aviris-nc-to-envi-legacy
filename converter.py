"""Streaming NetCDF-4 to ENVI conversion with optional external QUAC."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import threading

import h5py
import numpy as np
from band_quality import signal_issue
from nc_support import Grid, discover, make_grid, metadata, numeric, quality, safe_text, standard_fields, val


@dataclass(frozen=True)
class Options:
    level: str = "auto"
    correction: str = "auto"
    use_glt: bool = True
    mask_bad_bands: bool = True
    report: bool = False
    engine: Path | None = None
    grid: str = "auto"
    drop_bad: bool = False
    drop_empty: bool = False
    remove_bands: str = ""
    min_valid_percent: float = 0.

def find_engine(path=None):
    if path is not None:
        if not path.is_file() or path.name.lower() != "taskengine.exe":
            raise ValueError("Select ENVI's 64-bit taskengine.exe.")
        return path.resolve()
    override = os.environ.get("ENVI_TASKENGINE")
    if override:
        return find_engine(Path(override))
    found = shutil.which("taskengine.exe")
    if found:
        return Path(found)
    roots = {Path(os.environ.get(key,"C:/Program Files")) for key in ("ProgramFiles","ProgramW6432")}
    for root in sorted(roots):
        for pattern in ("Harris/ENVI*/IDL*/bin/bin.x86_64/taskengine.exe",
                        "NV5/ENVI*/IDL*/bin/bin.x86_64/taskengine.exe",
                        "Exelis/ENVI*/IDL*/bin/bin.x86_64/taskengine.exe"):
            for path in sorted(root.glob(pattern), reverse=True):
                if path.is_file():
                    return path
    raise ValueError("QUAC needs a locally installed licensed ENVI Atmospheric Correction Module. Select its taskengine.exe.")


def text_value(value):
    return re.sub(r"[\r\n{}]", " ", str(value)).strip().encode("ascii","backslashreplace").decode("ascii")


def write_header(path, fields):
    rows = ["ENVI"]
    for k,v in fields.items():
        if isinstance(v,(list,tuple,np.ndarray)):
            vals = [format(float(x),".12g") for x in v]
            v = "{\n " + ",\n ".join(", ".join(vals[i:i+12]) for i in range(0,len(vals),12)) + " }"
        rows.append(f"{k} = {v}")
    path.with_suffix(".hdr").write_text("\n".join(rows)+"\n", encoding="ascii")


def engine_quac(engine, source, folder, log, cancel):
    corrected = folder/"corrected.dat"
    request = {"taskName":"QUAC", "inputParameters":{
        "input_raster":{"factory":"URLRaster","url":str(source)},
        "sensor":"Generic / Unknown Sensor","output_raster_uri":str(corrected)}}
    console = folder/"task-console.txt"
    engine_log = folder/"engine.log"
    log("ENVI QUAC running. Large scenes may take several minutes.")
    with console.open("wb") as f:
        proc = subprocess.Popen([str(engine),"--license-timeout=20",f"--log={engine_log}","ENVI"],
                                stdin=subprocess.PIPE,stdout=f,stderr=f,cwd=folder,
                                creationflags=getattr(subprocess,"CREATE_NO_WINDOW",0))
        try:
            proc.stdin.write(json.dumps(request).encode("ascii"))
            proc.stdin.close()
            while proc.poll() is None:
                if cancel.wait(.25):
                    raise InterruptedError("Cancelled.")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
    if proc.returncode != 0 or not corrected.is_file():
        details = console.read_text(encoding="utf-8",errors="replace")[-2600:]
        diagnostic = engine_log.read_text(encoding="utf-8",errors="replace")[-1800:] if engine_log.exists() else ""
        raise RuntimeError(f"ENVI QUAC failed (exit {proc.returncode}).\n{details}\n{diagnostic}")
    return corrected


def read_quac(path, shape):
    header = path.with_suffix(".hdr").read_text(encoding="ascii",errors="replace")
    values = {k.strip():v.strip() for k,v in re.findall(r"(?m)^([\w ]+?)\s*=\s*([^{}\r\n]+)$",header)}
    shape_hdr = tuple(int(values[k]) for k in ("lines","samples","bands"))
    if (shape_hdr != shape or values.get("data type") != "12" or values.get("byte order") != "0" or
            values.get("header offset") != "0" or float(values.get("data ignore value","0")) != 0 or
            float(values.get("reflectance scale factor","0")) != 10000 or
            path.stat().st_size != math.prod(shape)*2):
        raise RuntimeError("Unexpected ENVI QUAC output. The product was not published.")
    h,w,b = shape
    interleave = values["interleave"].lower()
    layouts = {"bip":((h,w,b),(2,0,1)), "bil":((h,b,w),(1,0,2)), "bsq":((b,h,w),(0,1,2))}
    dims, order = layouts[interleave]
    return np.memmap(path,dtype="<u2",mode="r",shape=dims).transpose(order)


def cube_band(cube, order, band):
    key = [slice(None)] * 3
    key[order[0]] = band
    plane = np.asarray(cube[tuple(key)])
    return plane.T if order[1] > order[2] else plane


def decoded_plane(cube, plane, out_dtype, scale, offset, missing, low, high, unsigned):
    if unsigned:
        plane = plane.view(np.dtype(plane.dtype.str.replace("i", "u", 1)))
    valid = np.isfinite(plane) & ~np.isin(plane, missing)
    if low is not None:
        valid &= plane >= low
    if high is not None:
        valid &= plane <= high
    with np.errstate(over="ignore", invalid="ignore"):
        data = plane.astype(np.float64) * scale + offset
    valid &= np.isfinite(data) & (np.abs(data) <= np.finfo(out_dtype).max)
    # -9999 is reserved only in the exported raster.
    if np.any(valid & (data == -9999.)):
        raise ValueError(f"{cube.name} 的有效数值与 ENVI NoData (-9999) 冲突。")
    data[~valid] = -9999.
    return data.astype(out_dtype)


def packing(cube):
    a = cube.attrs
    scale = numeric(a, "scale_factor", 1.)
    offset = numeric(a, "add_offset", 0.)
    if not np.isfinite((scale, offset)).all() or scale == 0:
        raise ValueError("发现无效的 CF 数值比例或偏移。")
    unsigned = val(a,"_Unsigned").lower()=="true" and cube.dtype.kind=="i"
    values = [np.asarray(a[key]).reshape(-1) for key in ("_FillValue","missing_value") if key in a]
    limits = np.asarray(a.get("valid_range",[])).reshape(-1)
    if limits.size and limits.size!=2:
        raise ValueError("CF valid_range 必须是两个值。")
    if limits.size == 2:
        low,high=limits
    else:
        low,high=numeric(a,"valid_min",None),numeric(a,"valid_max",None)

    def unpack_attributes(v):
        if not unsigned:
            return v
        return np.asarray(v).astype(cube.dtype, casting="unsafe").view(np.dtype(cube.dtype.str.replace("i","u",1)))

    missing=np.concatenate([unpack_attributes(v) for v in values]) if values else np.array([],dtype=cube.dtype)
    low=None if low is None else unpack_attributes(low).item() if unsigned else float(low)
    high=None if high is None else unpack_attributes(high).item() if unsigned else float(high)
    if (low is not None and not np.isfinite(low)) or (high is not None and not np.isfinite(high)) or (
          low is not None and high is not None and low > high):
        raise ValueError("CF 有效范围无效。")
    return scale,offset,missing,low,high,unsigned


def mapped_band(source, indices, fill):
    if indices is None:
        return source
    mask, ij = indices
    dst = np.full(mask.shape, fill, dtype=source.dtype)
    dst[mask] = source[ij]
    return dst


def common_fields(h,product,path,grid,indices,good,sources,stage_quac=False,quac=False):
    c=product.cube
    base={"description":"{"+safe_text(f"{product.instrument}: {path.name} | {c.name} | {grid.method}")+"}",
          "samples":grid.shape[1],"lines":grid.shape[0],"bands":len(indices),"header offset":0,
          "file type":"ENVI Standard","interleave":"bsq","byte order":0,"sensor type":"Unknown",
          "instrument name":"{"+safe_text(product.instrument)+"}", "wavelength units":"Nanometers",
          "wavelength":product.wave[indices], "source band numbers":np.asarray(indices)+1,
          "source variable":"{"+safe_text(c.name)+"}", "source file":"{"+safe_text(path.name)+"}",
          "spatial processing":"{"+grid.method+"}", "source dimension order":list(product.axes),
          "band mask source":"{"+safe_text("; ".join(sources) or "none")+"}",
          "data units":safe_text(val(c.attrs,"units") or ("1" if product.kind=="reflectance" else "unspecified"))}
    for target,keys in {
        "source sensor name":("sensor",), "platform name":("platform","platform_name"),
        "source processing level":("processing_level",),
        "source title":("title",),"source summary":("summary",),
        "acquisition end time":("time_coverage_end","acquisition_end_time"),
        "flight line":("flight_line",),"scene id":("scene","scene_id"),
        "source product version":("product_version","version"),
    }.items():
        info=val(h.attrs,*keys)
        if info:
            base[target]="{"+safe_text(info)[:700]+"}"
    if product.fwhm is not None:
        base["fwhm"]=product.fwhm[indices]
    base.update(standard_fields(h,product,indices,good,quac=quac))
    base.update(grid.fields)
    return base


def inspect_nc(path, level="auto"):
    with h5py.File(path,"r") as h:
        p=discover(h,level)
        bands,rows,cols=(p.cube.shape[i] for i in p.axes)
        official=any(key in h for key in ("geolocation_lookup_table/line","location/glt_y"))
        return {"instrument":p.instrument,"level":p.kind,"cube":p.cube.name,"shape":[bands,rows,cols],
                "units":val(p.cube.attrs,"units"),"product_level":p.layer,
                "official_glt":official,"acquisition":val(h.attrs,"time_coverage_start","acquisition_time"),
                "notes":list(p.notes)}


def require_space(path, amount):
    if shutil.disk_usage(path).free < amount + 64*1024**2:
        raise OSError(f"{path} 可用空间不足，需要约 {amount / 1024**3:.2f} GiB 加运行余量。")


def convert(path: Path,out: Path,options: Options,log=print,cancel=None):
    cancel=cancel or threading.Event()
    if not 0<=options.min_valid_percent<=100:
        raise ValueError("最小有效像元占比应在 0–100% 之间。")
    with h5py.File(path,"r",rdcc_nbytes=128*1024**2) as h:
        product=discover(h,options.level)
        cube=product.cube
        quac=options.correction=="quac" or options.correction=="auto" and product.kind=="radiance"
        if quac and product.kind!="radiance":
            raise ValueError("QUAC 仅用于辐亮度。反射率产品可直接输出。")
        engine=find_engine(options.engine) if quac else None
        for warning in product.notes:
            log(warning)
        bands,rows,cols=(cube.shape[i] for i in product.axes)
        mode=options.grid if options.grid!="auto" else "auto" if options.use_glt else "native"
        grid=make_grid(h,product,(rows,cols),mode)
        source_grid=Grid({},(rows,cols),None,"source native rows and columns")
        good,band_sources,manual=quality(h,product,options.remove_bands,options.mask_bad_bands)
        static_good=good.copy()
        scale,offset,missing,low,high,unsigned=packing(cube)
        out_dtype=np.dtype("<u2" if quac else "<f8" if cube.dtype.itemsize>4 or cube.dtype.kind in "iu" and cube.dtype.itemsize>=4 else "<f4")
        data_type=12 if quac else 5 if out_dtype.itemsize==8 else 4
        nodata=0 if quac else -9999.
        label=("QUAC" if quac else "RFL" if product.kind=="reflectance" else "RDN") + ("_ORT" if grid.fields else "_native")
        out.mkdir(parents=True,exist_ok=True)
        stem = path.stem if path.stem.lower().endswith("_"+label.lower()) else f"{path.stem}_{label}"
        data=out/f"{stem}.dat"
        targets=[data,data.with_suffix(".hdr")]
        if options.report:
            targets.append(data.with_suffix(".json"))
        if any(p.exists() for p in targets):
            raise FileExistsError(f"同名输出已存在: {data.stem}")
        require_space(out,math.prod(grid.shape)*bands*out_dtype.itemsize)
        if quac:
            require_space(Path(tempfile.gettempdir()),rows*cols*bands*7)
        coverage = int(grid.indices[0].sum()) if grid.indices else math.prod(grid.shape)
        log(f"{product.instrument} / {product.kind} | {rows} × {cols} × {bands} → {grid.shape[0]} × {grid.shape[1]} [{grid.method}]")
        with tempfile.TemporaryDirectory(prefix="aviris-out-",dir=out) as stage_dir, \
             tempfile.TemporaryDirectory(prefix="aviris-envi-") as scratch_dir:
            stage,scratch=Path(stage_dir),Path(scratch_dir)
            staged_data=stage/data.name
            if quac:
                temp_radiance=scratch/"radiance.dat"
                with temp_radiance.open("wb") as f:
                    for b in range(bands):
                        if cancel.is_set():
                            raise InterruptedError("Cancelled.")
                        decoded_plane(cube,cube_band(cube,product.axes,b),np.dtype("<f4"),scale,offset,
                                      missing,low,high,unsigned).tofile(f)
                        if (b+1)%32==0 or b+1==bands:
                            log(f"读入辐亮度 {b+1}/{bands}")
                fields=common_fields(h,product,path,source_grid,np.arange(bands),good,band_sources)
                fields.update({"data type":4,"data ignore value":-9999.})
                if options.mask_bad_bands:
                    fields["bbl"]=static_good
                write_header(temp_radiance,fields)
                corrected=engine_quac(engine,temp_radiance,scratch,log,cancel)
                raster=read_quac(corrected,(rows,cols,bands))
            kept=[]
            reasons={}
            empty_bands=[]
            issues={}
            with staged_data.open("wb") as file:
                for b in range(bands):
                    if cancel.is_set():
                        raise InterruptedError("Cancelled.")
                    drop_bad = not static_good[b] and (options.drop_bad or b in manual)
                    if drop_bad:
                        reasons[b+1]="source/selected bad or discarded band"
                        continue
                    plane=raster[b] if quac else decoded_plane(cube,cube_band(cube,product.axes,b),out_dtype,
                                scale,offset,missing,low,high,unsigned)
                    plane=mapped_band(plane,grid.indices,nodata)
                    valid=plane!=nodata
                    percent=100.*int(valid.sum())/coverage
                    issue=signal_issue(plane[valid], quac or product.kind=="reflectance")
                    empty=issue in ("all NoData","all zero")
                    if issue:
                        issues[b+1]=issue
                        good[b]=False
                        if empty:
                            empty_bands.append(b+1)
                    if issue and (options.drop_empty if empty else options.drop_bad):
                        reasons[b+1]=issue
                    elif percent < options.min_valid_percent:
                        reasons[b+1]=f"valid coverage {percent:.6g}% below threshold"
                        good[b]=False
                    else:
                        plane.tofile(file)
                        kept.append(b)
                    if (b+1)%32==0 or b+1==bands:
                        log(f"写出波段 {b+1}/{bands}，保留 {len(kept)}")
            if quac:
                del raster
            if not kept:
                raise ValueError("筛选后没有波段可输出。")
            if not any(good[b] for b in kept):
                raise ValueError("输出没有带有效信号的可用波段。")
            indices=np.array(kept)
            fields=common_fields(h,product,path,grid,indices,good,band_sources,quac=quac)
            fields.update({"data type":data_type,"data ignore value":nodata,
                           "original band count":bands,"output band count":len(kept)})
            if options.mask_bad_bands:
                fields["bbl"]=good[indices]
            if issues:
                fields["signal flagged source bands"]=sorted(issues)
                for reason in sorted(set(issues.values())):
                    nums=[i for i,v in issues.items() if v==reason]
                    log(f"{reason} ({len(nums)}): {nums}")
                    key={"constant":"constant","all NoData":"nodata","all zero":"zero",
                         "uniform -0.01 placeholder":"placeholder"}[reason]
                    fields[key+" source bands"]=nums
            log(f"保留 {len(kept)}/{bands}，其中标记无效 {int((~good[indices]).sum())} 个波段")
            if empty_bands:
                fields["empty source bands"]=empty_bands
            if reasons:
                fields["removed source bands"]=sorted(reasons)
                fields["band removal reasons"]="{"+safe_text("; ".join(sorted(set(reasons.values()))))[:700]+"}"
            if product.notes:
                fields["conversion notes"]="{"+safe_text("; ".join(product.notes))+"}"
            if quac:
                fields.update({"reflectance scale factor":10000, "data units":"scaled apparent surface reflectance",
                               "atmospheric correction":"{ENVI QUAC}"})
            elif product.kind=="reflectance":
                # Some products use an ENVI-style division factor instead of CF packing.
                cf_packed=any(k in cube.attrs for k in ("scale_factor","add_offset"))
                factor=numeric(cube.attrs,"reflectance_scale_factor",1.) if not cf_packed else 1.
                if not np.isfinite(factor) or factor<=0:
                    raise ValueError("反射率比例因子无效。")
                fields["reflectance scale factor"]=factor
            fields.update(metadata(h,cube))
            write_header(staged_data,fields)
            length=math.prod(grid.shape)*len(kept)*out_dtype.itemsize
            if staged_data.stat().st_size!=length:
                raise OSError("ENVI 数据大小校验失败。")
            if options.report:
                report={"source":str(path),"instrument":product.instrument,"input_level":product.kind,
                        "cube":cube.name,"shape":[*grid.shape,len(kept)],"grid":grid.method,"quac":quac,
                        "source_band_numbers":[b+1 for b in kept],"removed_bands":reasons,"empty_bands":empty_bands,
                        "signal_issues":issues,"bad_source_bands":(np.flatnonzero(~good)+1).tolist(),
                        "valid_bands":int(good[indices].sum()),"source_attributes":fields["source netcdf attribute count"]}
                (stage/data.with_suffix(".json").name).write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n",encoding="utf-8")
            if cancel.is_set():
                raise InterruptedError("Cancelled.")
            published=[]
            try:
                for target in targets:
                    (stage/target.name).rename(target)
                    published.append(target)
            except OSError:
                for target in published:
                    target.unlink(missing_ok=True)
                raise
    log(f"完成: {data}")
    return data

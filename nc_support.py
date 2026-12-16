"""Spectral-product discovery, spatial references and provenance from NetCDF-4."""
from __future__ import annotations

import base64
import hashlib
from itertools import permutations
import json
import re
from dataclasses import dataclass

import h5py
import numpy as np
from pyproj import CRS

INTERNAL_ATTRIBUTES = {"DIMENSION_LIST", "REFERENCE_LIST", "CLASS"}
AVIRIS_VAPOR_INTERVALS = ((1350., 1433.), (1804., 1968.5))


def decoded(value):
    if isinstance(value, np.ndarray):
        if value.ndim == 0:
            return decoded(value.item())
        return [decoded(v) for v in value]
    if isinstance(value, (np.generic,)):
        return decoded(value.item())
    if isinstance(value, bytes):
        try:
            return value.decode("utf-8")
        except UnicodeDecodeError:
            return {"bytes_base64": base64.b64encode(value).decode("ascii")}
    if isinstance(value, (list, tuple)):
        return [decoded(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return {"nonfinite": str(value)}
    if value is None or isinstance(value, (str, float, int, bool)):
        return value
    return str(value)


def string(value):
    if value is None:
        return ""
    values = np.asarray(value).reshape(-1)
    if values.size != 1:
        return ""
    scalar = decoded(values[0])
    return str(scalar).strip() if isinstance(scalar,(str,float,int)) else ""


def safe_text(value):
    text = str(value).replace("\x00", "").replace("{", "[").replace("}", "]")
    return " ".join(text.split()).encode("ascii","backslashreplace").decode("ascii")


def val(attrs, *keys):
    for k in keys:
        result = string(attrs.get(k))
        if result:
            return result
    return ""


def numeric(attrs, key, default):
    if key not in attrs:
        return default
    content = np.asarray(attrs[key]).reshape(-1)
    if len(content) != 1:
        raise ValueError(f"{key} must be a scalar.")
    try:
        return float(content[0])
    except (TypeError, ValueError) as e:
        raise ValueError(f"Invalid numeric metadata {key}.") from e


def dataset(h, paths, ndim, kinds="iufb"):
    for path in paths:
        v = h.get(path)
        if isinstance(v, h5py.Dataset) and v.ndim == ndim and v.dtype.kind in kinds:
            return v
    return None


def product_label(h):
    label = val(h.attrs,"instrument","instrument_name","sensor","sensor_name","platform","title")
    index = " ".join((label, val(h.attrs,"title"), str(h.filename).split("\\")[-1])).upper()
    if re.search(r"\bEMIT\b|EMIT[_-]",index):
        return "EMIT"
    if "AVIRIS-3" in index or re.search(r"\bAV3\d{8}",index):
        return "AVIRIS-3"
    if "AVIRIS-NG" in index or "AVIRIS NG" in index or re.search(r"\bANG\d{8}",index):
        return "AVIRIS-NG"
    if "AVIRIS" in index:
        return label or "AVIRIS"
    return label or "CF hyperspectral NetCDF"


def find_cube(h, level):
    primary = {name: dataset(h,(f"{name}/{name}",name),3,"iuf") for name in ("radiance","reflectance")}
    if level != "auto" and primary.get(level) is not None:
        return level, primary[level]
    if level == "auto":
        matches = [(k,d) for k,d in primary.items() if d is not None]
        if len(matches)==1:
            actual, cube = matches[0]
            tag = val(h.attrs,"processing_level").upper()
            if (tag == "L1B" and actual=="reflectance") or (tag in {"L2A","2A"} and actual=="radiance"):
                raise ValueError("产品等级与主数据变量冲突，请核对输入。")
            return actual,cube
    candidates = {k: {p.name:p} if p is not None else {} for k,p in primary.items()}

    def inspect(_, obj):
        if not isinstance(obj,h5py.Dataset) or obj.ndim!=3 or obj.dtype.kind not in "iuf":
            return
        name = obj.name.rsplit("/",1)[-1].lower()
        st = val(obj.attrs,"standard_name").lower()
        signature = name + " " + st
        if any(x in signature for x in ("uncert", "quality", "flag", "mask", "error", "stddev", "variance")):
            return
        for k,names in {
            "radiance": {"calibrated_radiance","at_sensor_radiance","radiance_cube"},
            "reflectance": {"surface_reflectance","surface_hemispherical_directional_reflectance_factor","reflectance_cube"},
        }.items():
            if name in names or st in names or (k=="radiance" and st=="surface_upwelling_radiance_per_unit_wavelength_in_air"):
                candidates[k][obj.name]=obj

    h.visititems(inspect)
    matches=[(k,p) for k,group in candidates.items() if level in ("auto",k) for p in group.values()]
    if len(matches)!=1:
        raise ValueError("无法唯一识别辐亮度或反射率变量。请选择产品类型，或核对 NC 数据变量。")
    return matches[0]


def vector_var(h,cube,names,kinds="iufb"):
    from_group=[(cube.parent.name.rstrip("/")+"/"+name).lstrip("/") for name in names]
    paths=from_group+["sensor_band_parameters/"+name for name in names]+list(names)
    return dataset(h,paths,1,kinds)


def spectral_nm(v, fallback=""):
    if v is None:
        return None
    units=(val(v.attrs,"units") or fallback).lower().replace("µ","u").replace("μ","u")
    arr=np.asarray(v[:],dtype=np.float64)
    if units in {"nm","nanometer","nanometers","nanometre","nanometres"}:
        return arr
    if units in {"um","micrometer","micrometers","micrometre","micrometres","micron","microns"}:
        return arr*1000
    raise ValueError(f"波长或带宽缺少可识别的单位: {v.name}: {units!r}")


def axis_roles(h,cube,n):
    synonyms=({"wavelength","wavelengths","bands","band"},
              {"lines","line","northing","downtrack","y","lat","latitude","rows","row"},
              {"samples","sample","easting","crosstrack","x","lon","longitude","columns","column","cols"})
    hints=[]
    for candidates in synonyms:
        idx=[]
        for i,d in enumerate(cube.dims):
            names={d.label.lower(), *(p.rsplit("/",1)[-1].lower() for p in d.keys())}
            names.update(s.name.rsplit("/",1)[-1].lower() for s in d.values())
            if names & candidates:
                idx.append(i)
        hints.append(idx)
    ll=dataset(h,("lat","latitude","location/lat","location/latitude"),2)
    spatial=[]
    for names in (("lines","downtrack","northing","y","lat","latitude"),
                  ("samples","crosstrack","easting","x","lon","longitude")):
        group=cube.parent.name.rstrip("/")
        v=dataset(h,tuple(group+"/"+name for name in names)+names,1)
        spatial.append(len(v) if v is not None else None)
    if ll is not None:
        spatial=[x if x is not None else ll.shape[i] for i,x in enumerate(spatial)]
    lengths=(n,*spatial)
    choices=[axes for axes in permutations(range(3)) if all(
        (not hint or a in hint) and (length is None or cube.shape[a]==length)
        for a,hint,length in zip(axes,hints,lengths))]
    if len(choices)!=1:
        raise ValueError(f"无法可靠判断波段、行、列: {cube.name} {cube.shape}，维度候选 {choices}。")
    return choices[0]


@dataclass(frozen=True)
class Product:
    kind:str
    cube:h5py.Dataset
    instrument:str
    axes:tuple
    wave:np.ndarray
    fwhm:np.ndarray|None
    notes:tuple
    layer:str


def discover(h,level):
    kind,cube=find_cube(h,level)
    wavevar=vector_var(h,cube,("wavelength","wavelengths"))
    if wavevar is None:
        found=[s for d in cube.dims for s in d.values()
               if s.name.rsplit("/",1)[-1].lower() in {"wavelength","wavelengths"}]
        wavevar=found[0] if len(found)==1 else None
    wave=spectral_nm(wavevar)
    if wave is None or not len(wave) or not(np.isfinite(wave).all() and np.all(wave>0)):
        raise ValueError("缺少可用的波长向量。")
    widthvar=vector_var(h,cube,("fwhm","bandwidth","band_width","bandwidths"))
    notes=[]
    width=None
    if widthvar is not None:
        try:
            tentative=spectral_nm(widthvar,val(wavevar.attrs,"units"))
            if tentative.shape!=wave.shape or not np.isfinite(tentative).all() or np.any(tentative<=0):
                raise ValueError("带宽数量或数值不正确")
            width=tentative
        except ValueError as e:
            notes.append(f"源 FWHM 仅保留在自定义元数据中: {e}")
    if not np.all(np.diff(wave)>0):
        notes.append("源波长顺序非严格递增，输出按源波段顺序保留。")
    return Product(kind,cube,product_label(h),axis_roles(h,cube,len(wave)),wave,width,tuple(notes),val(h.attrs,"processing_level"))


def attrs_in_priority(h,cube):
    return (cube.attrs,cube.parent.attrs,h.attrs)


def attribute(h,cube,*keys):
    for attrs in attrs_in_priority(h,cube):
        for key in keys:
            if key in attrs:
                return attrs[key]
    return None


def band_texts(h,cube,count):
    raw=attribute(h,cube,"band names","band_names")
    if raw is None:
        node=vector_var(h,cube,("band_names","band_name"),"SOU")
        raw=node[:] if node is not None else None
    if raw is None:
        return None
    items=[safe_text(decoded(v)).replace(","," ") for v in np.asarray(raw).reshape(-1)]
    return items if len(items)==count and all(items) else None


def manual_bands(text,n):
    if not text.strip():
        return []
    output=set()
    for token in re.split(r"[\s,，;；]+",text.strip()):
        if not token:
            continue
        m=re.fullmatch(r"(\d+)(?:[-–](\d+))?",token)
        if not m:
            raise ValueError(f"无效的波段号或范围: {token}")
        left,right=int(m[1]),int(m[2] or m[1])
        if not 1<=left<=right<=n:
            raise ValueError(f"波段范围必须在 1–{n} 之间: {token}")
        output.update(range(left-1,right))
    return sorted(output)


def quality(h,product,manual="",apply_heuristic=True):
    n=len(product.wave)
    good=np.ones(n,dtype=bool)
    sources=[]
    for name, sense in (("bbl",True),("good_wavelengths",True),("good_bands",True),
                        ("bad_band_mask",False),("discarded_band_mask",False),("deprecated_band_mask",False)):
        v=vector_var(h,product.cube,(name,))
        raw=v[:] if v is not None else attribute(h,product.cube,name)
        if raw is None:
            continue
        a=np.asarray(raw).reshape(-1)
        if a.size!=n or not np.isin(a,[0,1]).all():
            raise ValueError(f"{name} 不是与波段数对应的二值向量。")
        good &= a.astype(bool) if sense else ~a.astype(bool)
        sources.append(v.name if v is not None else name)
    for name in ("bad_band_indices","discarded_band_indices","deprecated_band_indices"):
        node=vector_var(h,product.cube,(name,))
        if node is None:
            continue
        origin=val(node.attrs,"start_index","index_base")
        meaning=val(node.attrs,"long_name","description").lower()
        if not origin:
            origin="1" if re.search(r"\b1[- ]based\b|\bone[- ]based\b",meaning) else (
                "0" if re.search(r"\b0[- ]based\b|\bzero[- ]based\b",meaning) else "")
        if origin not in ("0","1"):
            continue
        idx=np.asarray(node[:],dtype=float)-int(origin)
        if not np.isfinite(idx).all() or not np.equal(idx,np.floor(idx)).all() or np.any((idx<0)|(idx>=n)):
            raise ValueError(f"源无效波段索引越界: {node.name}")
        good[idx.astype(int)]=False
        sources.append(node.name)
    # Status labels have explicit semantics, unlike unnamed numeric quality flags.
    node=vector_var(h,product.cube,("band_status","band_quality_status"),"iufSOU")
    status=node[:] if node is not None else attribute(h,product.cube,"band_status")
    negative={"bad","invalid","damaged","discarded","deprecated","retired","rejected","excluded","unused","unusable","missing","empty"}
    if status is not None:
        st=np.asarray(status).reshape(-1)
        if len(st)==n and st.dtype.kind in "SOU":
            good &= ~np.isin([string(x).lower() for x in st],tuple(negative))
            sources.append("band status labels")
        elif node is not None and len(st)==n:
            vals=np.asarray(node.attrs.get("flag_values",[])).reshape(-1)
            meanings=val(node.attrs,"flag_meanings").lower().split()
            bad=[v for v,m in zip(vals,meanings) if m in negative] if len(vals)==len(meanings) else []
            if bad:
                good &= ~np.isin(st,bad)
                sources.append("CF band status flags")
    if not sources and apply_heuristic and product.instrument=="AVIRIS-3":
        for start,stop in AVIRIS_VAPOR_INTERVALS:
            good &= ~((product.wave>=start)&(product.wave<=stop))
        sources.append("AVIRIS-3 wavelength intervals, estimated")
    remove=manual_bands(manual,n)
    if remove:
        good[remove]=False
        sources.append("manual original band indices")
    return good,sources,remove


def _projection_node(h,cube,default):
    name=val(cube.attrs,"grid_mapping")
    names=[name.split()[0].rstrip(":")] if name else []
    names += default
    for k in names:
        node=h.get(k) if k.startswith("/") else cube.parent.get(k)
        if node is None:
            node=h.get(k)
        if node is not None:
            return node
    return None


def _crs(h,cube,default):
    node=_projection_node(h,cube,default)
    for obj in (node,cube,cube.parent,h):
        if obj is None:
            continue
        declared=val(obj.attrs,"crs_wkt","spatial_ref","coordinate_system_string")
        if declared:
            return CRS.from_user_input(declared),node
        if "grid_mapping_name" in obj.attrs:
            vals={k:decoded(v) for k,v in obj.attrs.items() if k not in INTERNAL_ATTRIBUTES}
            vals={k:v[0] if isinstance(v,list) and len(v)==1 else v for k,v in vals.items()}
            return CRS.from_cf(vals),node
    return None,node


def _geotransform(*objects):
    for obj in objects:
        if obj is None:
            continue
        for name in ("GeoTransform","geotransform","geo_transform"):
            if name not in obj.attrs:
                continue
            raw=np.asarray(obj.attrs[name]).reshape(-1)
            values=[float(n) for n in re.split(r"[\s,]+",string(raw[0])) if n] if len(raw)==1 else raw.astype(float)
            if len(values)!=6 or not np.isfinite(values).all():
                raise ValueError("GeoTransform 必须含有 6 项有限值。")
            return np.array(values,dtype=float)
    return None


def _from_axes(y,x,shape):
    if (len(y),len(x))!=tuple(shape) or min(shape)<2:
        raise ValueError("坐标轴长度与影像尺寸不一致。")
    # AVIRIS axis coordinates describe the centers of cells.
    dx,dy=np.diff(x),np.diff(y)
    atol=max(abs(dx[0]),abs(dy[0]))*1e-4
    if not np.isfinite(x).all() or not np.isfinite(y).all() or not (
        np.allclose(dx,dx[0],rtol=1e-6,atol=atol) and np.allclose(dy,dy[0],rtol=1e-6,atol=atol)
    ):
        raise ValueError("坐标轴间距不规则，不能写成标准 ENVI 投影。")
    return np.array([x[0]-dx[0]/2,dx[0],0,y[0]-dy[0]/2,0,dy[0]])


def _map_header(crs, affine):
    x0,dx,rx,y0,ry,dy=map(float,affine)
    angle=0.
    sx,sy=dx,-dy
    if abs(rx)>1e-10 or abs(ry)>1e-10:
        sx,sy=np.hypot(dx,rx),np.hypot(dy,ry)
        if not (sx>0 and np.isclose(sx,sy,rtol=1e-7,atol=0) and
                np.allclose([rx,dx],[ry,-dy],rtol=1e-7,atol=sx*1e-8)):
            raise ValueError("源网格的剪切或非方形旋转无法用已验证的 ENVI 地图格式保留。")
        angle=float(np.degrees(np.arctan2(rx,dx)))
    elif sx<=0 or sy<=0:
        raise ValueError("此源网格的翻转方向没有可安全保留的 ENVI 映射。")
    if crs is None:
        raise ValueError("源文件给出了地图坐标，但缺少可验证的 CRS。")
    epsg=crs.to_epsg()
    fmt=lambda x:format(x,".16g")
    grid=", ".join(map(fmt,(1,1,x0,y0,sx,sy)))
    if epsg and (32601<=epsg<=32660 or 32701<=epsg<=32760):
        label="UTM"
        tail=f", {epsg%100}, {'North' if epsg//100==326 else 'South'}, WGS-84, units=Meters"
    elif crs.is_geographic and epsg==4326:
        label="Geographic Lat/Lon"
        tail=", WGS-84, units=Degrees"
    elif crs.is_projected and crs.axis_info and all(a.unit_name.lower() in {"metre","meter"} for a in crs.axis_info[:2]):
        label="Arbitrary"
        tail=", units=Meters"
    else:
        raise ValueError("此坐标系统当前缺少安全的 ENVI 写出路径。")
    if angle:
        tail+=f", rotation={fmt(angle)}"
    return {"map info":f"{{{label}, {grid}{tail}}}",
            "coordinate system string":"{"+crs.to_wkt("WKT1_GDAL")+"}"}


def existing_grid(h,product,shape):
    cube=product.cube
    group=cube.parent.name.rstrip("/")
    src=lambda names:dataset(h,tuple(group+"/"+name for name in names)+names,1)
    x=src(("easting","x","lon","longitude"))
    y=src(("northing","y","lat","latitude"))
    crs,node=_crs(h,cube,["transverse_mercator","crs","spatial_ref"])
    both = x is not None and y is not None and (len(y),len(x))==tuple(shape)
    # EMIT's root geotransform describes its GLT, not the native cube.
    has_glt = any(a in h for a in ("geolocation_lookup_table/line","location/glt_y"))
    # Generic dimension variables named x/y may be plain indices, not map axes.
    if both and has_glt and {x.name.rsplit("/",1)[-1],y.name.rsplit("/",1)[-1]}=={"x","y"}:
        known_units={"m","meters","metres","meter","metre","degrees_east","degrees_north"}
        both=all(val(a.attrs,"units").lower() in known_units for a in (x,y))
    if both and crs is None:
        xt,yt=val(x.attrs,"units").lower(),val(y.attrs,"units").lower()
        if "degrees_east" in xt and "degrees_north" in yt:
            crs=CRS.from_epsg(4326)
        elif not any(t in {"m","meters","metres","meter","metre"} for t in (xt,yt)):
            both=False
    marked=(val(cube.attrs,"orthorectified","Orthorectified") or val(h.attrs,"orthorectified","Orthorectified")).lower() in {"true","yes","1"}
    if has_glt and not marked and not both:
        return None
    affine=_geotransform(node,cube,h)
    if both:
        by_axes=_from_axes(y[:],x[:],shape)
        if affine is not None and not np.allclose(affine,by_axes,rtol=0,atol=max(abs(by_axes[1]),abs(by_axes[5]))*.001):
            raise ValueError("源投影坐标轴与 GeoTransform 互相矛盾。")
        if affine is None:
            affine=by_axes
    if affine is None:
        if marked:
            raise ValueError("产品宣称已正射，但无法核对其坐标参数。")
        return None
    return _map_header(crs,affine)


@dataclass(frozen=True)
class Grid:
    fields:dict
    shape:tuple
    indices:tuple|None
    method:str


def make_grid(h,product,shape,mode):
    try:
        existing=existing_grid(h,product,shape)
    except ValueError:
        if mode=="native":
            return Grid({},shape,None,"native rows and columns; source georeference retained as metadata only")
        raise
    if existing is not None:
        return Grid(existing,shape,None,"source projected grid")
    if mode=="native":
        return Grid({},shape,None,"source native rows and columns")
    if "geolocation_lookup_table" in h:
        group=h["geolocation_lookup_table"]
        names=("line","sample")
        label="AVIRIS source GLT"
    elif "location/glt_x" in h or "location/glt_y" in h:
        group=h["location"]
        names=("glt_y","glt_x")
        label="EMIT source GLT"
    else:
        if mode=="ort":
            raise ValueError("没有可验证的已有正射网格或源产品 GLT。可选原始 H×W。")
        return Grid({},shape,None,"source native rows and columns")
    line,sample=[dataset(group,[name],2,"iuf") for name in names]
    if line is None or sample is None or line.shape!=sample.shape:
        raise ValueError("源 GLT 不完整或尺寸不一致。")
    raw=[]
    for v in (line,sample):
        plane=np.asarray(v[:],dtype=np.float64)
        for key in ("_FillValue","missing_value"):
            if key in v.attrs:
                plane[np.isin(plane,np.asarray(v.attrs[key]).reshape(-1))]=0
        plane[np.isnan(plane)]=0
        raw.append(plane)
    if label.startswith("AVIRIS"):
        raw=[abs(a) for a in raw]
    for a,size in zip(raw,shape):
        if not np.isfinite(a).all() or not np.equal(a,np.floor(a)).all() or np.any((a<0)|(a>size)):
            raise ValueError("源 GLT 含非法索引。")
    mask=(raw[0]>0)&(raw[1]>0)
    if not mask.any():
        raise ValueError("源 GLT 没有任何有效映射。")
    inds=tuple(a[mask].astype(np.int32)-1 for a in raw)
    crs,node=_crs(h,product.cube,["transverse_mercator","crs","spatial_ref"])
    if crs is None and label.startswith("EMIT"):
        # Official EMIT files declare geographic WGS84 through their CF spatial reference.
        # Absence in an imitator is an error, rather than assuming a datum.
        raise ValueError("EMIT GLT 缺少可验证的 WGS84 CRS。")
    affine=_geotransform(node,group,h)
    x,y=dataset(group,["easting","x"],1),dataset(group,["northing","y"],1)
    if x is not None and y is not None:
        from_axes=_from_axes(y[:],x[:],mask.shape)
        if affine is not None and not np.allclose(affine,from_axes,rtol=0,atol=abs(from_axes[1])*.001):
            raise ValueError("源 GLT 坐标轴与 GeoTransform 互相矛盾。")
        if affine is None:
            affine=from_axes
    if affine is None:
        raise ValueError("源 GLT 缺少可验证的坐标参数。")
    return Grid(_map_header(crs,affine),mask.shape,(mask,inds),label)


def standard_fields(h,product,indices,good,quac=False):
    c=product.cube
    defaults={}
    for key, aliases in {
        "acquisition time":("acquisition_time","time_coverage_start","acquisition time","start_time"),
        "default stretch":("default_stretch","default stretch"),
        "z plot titles":("z_plot_titles","z plot titles"),
    }.items():
        a=attribute(h,c,*aliases)
        if a is None or key=="default stretch":
            # A free-form source stretch is retained under its source metadata key.
            continue
        items=[safe_text(decoded(k)).replace(","," ") for k in np.asarray(a).reshape(-1)]
        if key=="acquisition time" and len(items)==1:
            defaults[key]=items[0]
        elif key=="z plot titles" and len(items)==2 and all(items):
            defaults[key]="{"+", ".join(items)+"}"
    for key in ("sun azimuth","sun elevation","cloud cover"):
        a=attribute(h,c,key,key.replace(" ","_"))
        if a is not None:
            try:
                v=float(string(a))
                if (key=="sun azimuth" and 0<=v<=360) or (key=="sun elevation" and -90<=v<=90) or (key=="cloud cover" and 0<=v<=100):
                    defaults[key]=v
            except ValueError:
                pass
    names=band_texts(h,c,len(product.wave))
    names=names or [f"Band {i+1}: {w:.3f} nm" for i,w in enumerate(product.wave)]
    defaults["band names"]="{\n "+",\n ".join(", ".join(a) for a in np.array_split([names[i] for i in indices],max(1,int(np.ceil(len(indices)/7)))))+" }"
    raw=attribute(h,c,"default_bands","default bands")
    preferred=[]
    if raw is not None:
        try:
            b=np.asarray(raw,dtype=float).reshape(-1)
            if len(b) in (1,3) and np.isfinite(b).all() and np.equal(b,np.floor(b)).all():
                mapto={idx+1:j+1 for j,idx in enumerate(indices) if good[idx]}
                preferred=[mapto[int(i)] for i in b]
        except (ValueError,TypeError,KeyError):
            pass
    vis=[j for j in range(len(indices)) if good[indices[j]]] or list(range(len(indices)))
    defaults["default bands"]=preferred or [min(vis,key=lambda j:abs(product.wave[indices[j]]-w))+1 for w in (650,550,470)]
    for key in ("solar irradiance","z plot average","z plot range"):
        val_array=attribute(h,c,key,key.replace(" ","_"))
        if val_array is None:
            node=vector_var(h,c,(key.replace(" ","_"),))
            val_array=node[:] if node is not None else None
        if val_array is None or (quac and key.startswith("z plot")):
            continue
        try:
            a=np.asarray(val_array,dtype=float).reshape(-1)
            if np.isfinite(a).all():
                if key=="z plot range" and len(a)==2 and a[0]<a[1]:
                    defaults[key]=a
                elif key!="z plot range" and len(a)==len(product.wave):
                    defaults[key]=a[indices]
        except (ValueError,TypeError):
            pass
    return defaults


def metadata(h,cube):
    """Keep object/attribute metadata separate from ENVI operational keywords."""
    result={}
    count=0
    auxiliary=[]
    keys=set()

    def put(path,name,value):
        token=f"nc {path} {name}"
        key=" ".join(re.sub(r"[^a-z0-9]+"," ",token.lower()).split())
        if len(key)>110 or key in keys:
            digest=hashlib.sha256(token.encode()).hexdigest()[:12]
            key=key[:90].rstrip()+" "+digest
        keys.add(key)
        if value is None:
            return
        if isinstance(value,str) and len(value)<=700 and value.isascii() and all(
            31<ord(c)<127 and c not in "{},[]" for c in value
        ):
            result[key]="{"+value+"}"
            return
        if isinstance(value,(bool,int,float)):
            result[key]=int(value) if isinstance(value,bool) else value
            return
        if isinstance(value,list) and len(value)<=64 and all(isinstance(v,(int,float)) for v in value):
            result[key]=value
            return
        serialized=json.dumps(value,ensure_ascii=True,separators=(",",":"))
        encoded=base64.b64encode(serialized.encode("ascii")).decode("ascii")
        parts=[encoded[i:i+720] for i in range(0,len(encoded),720)]
        result[key+" encoding"]="{Base64 of JSON, join numbered parts}"
        for i,part in enumerate(parts,1):
            result[f"{key} part {i:04d}"]="{"+part+"}"

    def visit(path,obj):
        nonlocal count
        path="/"+path if path else "/"
        put(path,"object path",path)
        attr_names=[k for k in sorted(obj.attrs) if k not in INTERNAL_ATTRIBUTES]
        if attr_names:
            put(path,"original attribute names",attr_names)
        for attr in attr_names:
            count+=1
            put(path,"attr "+attr,decoded(obj.attrs[attr]))
        if isinstance(obj,h5py.Dataset):
            put(path,"shape",list(obj.shape))
            put(path,"dtype",str(obj.dtype))
            if obj.chunks:
                put(path,"chunk shape",list(obj.chunks))
            if obj.compression:
                put(path,"compression",obj.compression)
            if obj.scaleoffset is not None:
                put(path,"storage scale offset",obj.scaleoffset)
            for i,d in enumerate(obj.dims):
                names=[s.name for s in d.values()]
                if d.label or names:
                    put(path,f"axis {i} scales",{"label":d.label,"datasets":names})
            is_dimension_only=val(obj.attrs,"NAME").startswith("This is a netCDF dimension but not a netCDF variable")
            if obj.ndim<=1 and obj.size<=8192 and not is_dimension_only:
                put(path,"values",decoded(obj[...]))
            elif not is_dimension_only and obj.name!=cube.name:
                auxiliary.append(path)
                put(path,"source array",f"{h.filename.rsplit(chr(92),1)[-1].rsplit('/',1)[-1]}::{path}")

    visit("",h)
    h.visititems(visit)
    result["source netcdf attribute count"]=count
    result["source array handling"]="{Multidimensional auxiliary arrays and vectors over 8192 elements are documented by source path}"
    if auxiliary:
        result["source auxiliary object count"]=len(auxiliary)
    return result



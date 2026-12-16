"""Convert ENVI and TIFF cubes into label-editor compatible MATLAB v5 files."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path
import re
import sys
import shutil
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
from PIL import Image
import rasterio
from scipy.io import loadmat, savemat, whosmat
from band_quality import signal_issue

MAX_BYTES = 1_990_000_000


@contextmanager
def raster(path, header=None):
    path = Path(path)
    if path.suffix.lower() == '.hdr':
        stem = path.with_suffix('')
        matches = [p for p in [stem]+[Path(str(stem)+e) for e in
                   ('.dat','.img','.bil','.bsq','.bip','.raw','.bin','.envi','.sli')] if p.is_file()]
        if len(matches) != 1:
            raise ValueError('无法唯一匹配 HDR，请直接选择数据文件。')
        header, path = path, matches[0]
    with TemporaryDirectory() as temp:
        if header and header.resolve() not in (path.with_suffix('.hdr').resolve(), Path(str(path)+'.hdr').resolve()):
            # GDAL needs the pair under a common basename. Never replace a source HDR.
            import os
            target = Path(temp)/'input.dat'
            shutil.copyfile(header, target.with_suffix('.hdr'))
            try:
                os.link(path, target)
            except OSError:
                shutil.copyfile(path, target)
            path = target
        with rasterio.open(path, sharing=False) as src:
            if src.driver not in ('GTiff','ENVI','PNG') or any(np.dtype(t).kind not in 'uif' for t in src.dtypes):
                raise ValueError('需要实数 ENVI、TIFF 或 PNG 栅格。')
            if src.driver == 'ENVI':
                m = src.tags(ns='ENVI')
                expected = int(m.get('header_offset',0))+src.width*src.height*src.count*np.dtype(src.dtypes[0]).itemsize
                if path.stat().st_size < expected:
                    raise ValueError('ENVI 文件长度不足，请检查 HDR 和数据是否匹配。')
            yield src


def metadata(src):
    tags = {k.lower().replace(' ','_'):v for k,v in {**src.tags(),**src.tags(ns='ENVI')}.items()}

    def vector(key, default):
        if key not in tags:
            return default
        vals = np.array([float(t) for t in re.split(r'[,\s]+',tags[key].strip(' {}\n\r\t'))])
        if len(vals)!=src.count or not np.isfinite(vals).all():
            raise ValueError(f'{key} 与波段数不匹配或含无效值。')
        return vals

    good = vector('bbl',np.ones(src.count))
    if not np.isin(good,[0,1]).all():
        raise ValueError('BBL 必须为 0 或 1。')
    wave = vector('wavelength',None)
    unit = tags.get('wavelength_units','').strip('{} ').lower()
    if wave is not None and unit in ('micrometers','micrometer','microns','µm','um','μm'):
        wave *= 1000
    try:
        ids = vector('source_band_numbers',np.arange(1,src.count+1))
    except ValueError:
        # ENVI subsets standard fields but can copy custom vectors unchanged.
        matches = [re.match(r'Band\s+(\d+):\s*([.\d]+)\s*nm', text or '', re.I)
                   for text in src.descriptions]
        if wave is not None and all(matches) and np.allclose(
                [float(m[2]) for m in matches], wave, rtol=0, atol=.002):
            ids = np.array([int(m[1]) for m in matches])
            tags['id_source']='subset band names'
        else:
            ids = np.arange(1,src.count+1)
            tags['id_source']='local numbering (stale source band vector)'
    if np.any(ids<1) or np.any(ids!=np.floor(ids)) or len(set(ids))!=len(ids):
        raise ValueError('原始波段编号无效。')
    factor = float(tags.get('reflectance_scale_factor',1))
    if not np.isfinite(factor) or factor<=0:
        raise ValueError('反射率缩放因子无效。')
    return good.astype(bool),wave,ids.astype(int),factor,tags


def plane(src,i,factor):
    raw = src.read(i+1,masked=True)
    scale,offset = src.scales[i],src.offsets[i]
    if not np.isfinite([scale,offset]).all() or not scale:
        raise ValueError('无效比例因子或偏移量。')
    if factor!=1 and (scale!=1 or offset!=0):
        if not np.isclose(scale,1/factor) or offset:
            raise ValueError('存在冲突的反射率缩放。')
    x = raw.data.astype('f4')
    valid = np.isfinite(x) & ~np.ma.getmaskarray(raw)
    x[~valid] = 0
    if factor!=1:
        x /= factor
    else:
        x *= scale
        x += offset
    x[~valid] = 0
    if not np.isfinite(x).all():
        raise ValueError('转换结果超出 float32 范围。')
    return x,valid


def label_raster(src, path):
    with raster(path) as lab:
        if lab.shape!=src.shape:
            raise ValueError('分类图与光谱影像尺寸不一致。')
        if src.crs and lab.crs:
            relative = ~src.transform * lab.transform
            corners = [(x,y) for x in (0,src.width) for y in (0,src.height)]
            if src.crs!=lab.crs or any(not np.allclose(relative*p,p,rtol=0,atol=.01) for p in corners):
                raise ValueError('分类图坐标系或像元网格不一致，请先对齐。')
        if lab.count==1:
            return lab.read(1,masked=True).filled(0), {}
        if lab.count not in (3,4) or lab.dtypes[0]!='uint8':
            raise ValueError('分类图应是单通道编号图或 8 位 RGB/RGBA 分类图。')
        rgb = lab.read([1,2,3]).astype('uint32')
        code = rgb[0]*65536 + rgb[1]*256 + rgb[2]
        if lab.count==4:
            code[lab.read(4)==0]=0
        colors = np.unique(code[code!=0])
        if len(colors)>256:
            raise ValueError('分类图颜色超过 256 种，请改用单通道类别图。')
        return np.searchsorted(np.r_[0,colors],code), {k:f'#{c:06X}' for k,c in enumerate(colors,1)}


def read_labels(shape, roi, tiff, mat):
    if mat:
        values = loadmat(mat, variable_names=['map']).get('map')
        if (values is None or values.shape != shape or values.dtype.kind not in 'biuf'
                or values.min() < 0 or values.max() > 65535):
            raise ValueError('The label MAT needs an integer map of the same shape, using codes 0–65535.')
        return values, {}
    labels = np.zeros(shape, dtype=np.uint16)
    if not roi:
        return labels, {}
    coords_by_id, names, color_by_id = {}, {}, {}
    if tiff:
        with Image.open(tiff) as image:
            rgb = np.asarray(image.convert('RGB'))
        if rgb.shape[:2] != shape:
            raise ValueError('The TIFF and source raster dimensions disagree.')
    else:
        rgb = None
    regions = ElementTree.parse(roi).findall('./Region')
    if not regions:
        raise ValueError('未找到 ENVI Pixel ROI。')
    conflicts = set()
    for k, region in enumerate(regions, 1):
        names[k] = region.attrib['name']
        points = np.concatenate([
            np.fromstring(node.text or '', sep=' ', dtype=np.int64).reshape(-1, 2)
            for node in region.findall('./PixelDef/Coordinates')
        ])
        x, y = points.T
        if (not len(x) or np.any(x < 0) or np.any(x >= shape[1]) or np.any(y < 0)
                or np.any(y >= shape[0]) or k > 65535):
            raise ValueError(f'Unexpected pixel coordinates or ID for ROI {k}.')
        indices = y * shape[1] + x
        coords_by_id[k] = set(indices.tolist())
        conflicts.update(indices[labels[y, x] != 0].tolist())
        labels[y, x] = k
        if rgb is not None:
            colors, counts = np.unique(rgb[y, x], axis=0, return_counts=True)
            color_by_id[k] = colors[counts.argmax()]
    if conflicts and rgb is None:
        raise ValueError('Overlapping ROI pixels need the matching classification TIFF.')
    for idx in conflicts:
        y, x = divmod(idx, shape[1])
        matches = [k for k, coords in coords_by_id.items()
                   if idx in coords and np.array_equal(color_by_id[k], rgb[y, x])]
        if len(matches) != 1:
            raise ValueError(f'Cannot disambiguate overlapping ROI at row {y + 1}, column {x + 1}.')
        labels[y, x] = matches[0]
    if rgb is not None and not np.array_equal(labels != 0, rgb.any(axis=-1)):
        raise ValueError('ROI and TIFF have different annotation footprints.')
    return labels, names


def labels_for(src,args):
    file = args.labels
    if file and file.suffix.lower()=='.xml':
        args.roi=file
    if file and file.suffix.lower()=='.mat':
        args.labels_mat=file
    if args.roi or args.labels_mat:
        labels,names = read_labels(src.shape,args.roi,args.tiff,args.labels_mat)
    elif file or args.tiff:
        labels,names = label_raster(src,file or args.tiff)
    else:
        return np.zeros(src.shape,dtype='u1'),{}
    if (labels.shape!=src.shape or labels.dtype.kind not in 'biuf' or not np.isfinite(labels).all()
            or labels.min()<0 or labels.max()>65535 or not np.equal(labels,np.floor(labels)).all()):
        raise ValueError('标签应为 H×W 的 0–65535 整数。')
    if args.names:
        for row in args.names.read_text(encoding='utf-8-sig').splitlines():
            if row.strip():
                k,name=row.split('.',1)
                names[int(k)]=name.strip()
    for code in np.unique(labels):
        if code:
            names.setdefault(int(code),f'Label {code}')
    return labels.astype('u1' if labels.max()<=255 else '<u2'),names


def export(args,log=print):
    output = args.output
    if output.suffix.lower()!='.mat':
        raise ValueError('请选择 .mat 输出路径。')
    if output.exists():
        raise FileExistsError(output)
    output.parent.mkdir(parents=True,exist_ok=True)
    with raster(args.envi,args.header) as src, TemporaryDirectory(dir=output.parent) as temp:
        if (output.parent/'inventory.json').exists() or (output.parent/'标签.txt').exists():
            raise FileExistsError('此目录已有标签或波段信息，请使用新的输出文件夹。')
        if src.driver=='PNG':
            raise ValueError('PNG 仅作为标签输入。')
        good,wave,ids,factor,tags=metadata(src)
        labels,names=labels_for(src,args)
        stage=Path(temp)
        log(f'{src.height} × {src.width} × {src.count}  ·  {src.driver}  ·  检查波段')
        # Spool in MATLAB column order. Read each input band only once.
        kept,issues=[],{}
        with (stage/'planes').open('wb') as f:
            for i in range(src.count):
                if i%16==0:
                    log(f'读取波段 {i+1} / {src.count}')
                issue='BBL' if not good[i] else None
                if not issue or args.keep_all:
                    x,valid=plane(src,i,factor)
                    issue=issue or signal_issue(x[valid])
                if issue:
                    issues[int(ids[i])]=issue
                    if not args.keep_all:
                        continue
                kept.append(i)
                x.T.tofile(f)
        if not kept or len(issues)==src.count:
            raise ValueError('没有可用波段，请检查输入文件和 BBL。')
        h,w=src.shape
        n=len(kept)
        height=MAX_BYTES//(w*n*4)
        if not height:
            raise ValueError('单行超出 MAT v5 限制。')
        parts=(h+height-1)//height
        height=(h+parts-1)//parts
        log(f'保留 {n} / {src.count} 波段，输出 {parts} 个 MAT 文件')
        products=[]
        entries=[]
        data=np.memmap(stage/'planes',dtype='f4',mode='r',shape=(h,w,n),order='F')
        try:
            for part,start in enumerate(range(0,h,height),1):
                end=min(h,start+height)
                stem=output.stem if parts==1 else f'{output.stem}_part{part:03d}'
                mat=stage/(stem+'.mat')
                tile=data[start:end]
                mask=labels[start:end]
                if mask.any() and np.any(~tile[mask!=0].any(axis=-1)):
                    raise ValueError('标签落在空光谱上，请核对标签位置。')
                log(f'保存并校验 {mat.name}，行 {start+1}–{end}')
                savemat(mat,{'data':tile,'map':mask},appendmat=False)
                if ({k:s for k,s,_ in whosmat(mat)}!={'data':tile.shape,'map':mask.shape}
                        or not np.array_equal(loadmat(mat,variable_names=['map'])['map'],mask)):
                    raise OSError('MAT 回读校验失败。')
                products.append(mat)
                entries.append(dict(crop=stem,shape=list(tile.shape),dtype='float32',
                    wavelengths_nm=wave[kept].tolist() if wave is not None else [],
                    original_band_numbers=ids[kept].tolist(),original_band_count=int(tags.get('original_band_count',ids.max())),
                    band_number_source=tags.get('id_source','source_band_numbers' if 'source_band_numbers' in tags else 'local'),
                    transform=list(src.window_transform(((start,end),(0,w))))[:6],
                    crs=src.crs.to_string() if src.crs else None,
                    good_bands=[int(ids[i]) not in issues for i in kept],source_reflectance_scale_factor=factor,
                    input_file=args.envi.name,source_rows=[start+1,end],band_issues=issues,
                    removed_band_numbers=[] if args.keep_all else list(issues),scale=1.,nodata=0.,
                    background_label=0,classes=names))
        finally:
            data._mmap.close()
        inventory=stage/'inventory.json'
        if (output.parent/inventory.name).exists():
            raise FileExistsError('目录已有 inventory.json，请使用新的输出文件夹，避免混用波段信息。')
        inventory.write_text(json.dumps(entries,ensure_ascii=False,indent=2),encoding='utf8')
        products.append(inventory)
        if names:
            txt=stage/'标签.txt'
            txt.write_text(''.join(f'{k}.{v}\n' for k,v in sorted(names.items())),encoding='utf8')
            products.append(txt)
        published=[]
        try:
            for item in products:
                target=output.parent/item.name
                if target.exists():
                    raise FileExistsError(target)
                item.rename(target)
                published.append(target)
        except OSError:
            for p in published:
                p.unlink(missing_ok=True)
            raise
        log(f'完成 · {n} 波段 · {parts} 个 MAT · {output.parent}')
        return entries


def parse(argv):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('envi',type=Path)
    p.add_argument('output',type=Path)
    p.add_argument('--header',type=Path)
    group=p.add_mutually_exclusive_group()
    for flag in ('--labels','--roi','--labels-mat'):
        group.add_argument(flag,type=Path)
    p.add_argument('--tiff',type=Path)
    p.add_argument('--names',type=Path)
    p.add_argument('--keep-all',action='store_true')
    p.add_argument('--log',type=Path)
    return p.parse_args(argv)


if __name__=='__main__':
    if len(sys.argv)==1 or sys.argv[1]=='--ui-smoke':
        from mat_gui import launch
        launch(parse,export,sys.argv[2] if len(sys.argv)>2 else None)
    else:
        args=parse(sys.argv[1:])

        def emit(text):
            if args.log:
                with args.log.open('a',encoding='utf8') as log:
                    log.write(text+'\n')
            if sys.stdout:
                print(text,flush=True)

        try:
            export(args,emit)
        except Exception as exc:
            emit(str(exc))
            raise SystemExit(1)


from pathlib import Path
import re
import tempfile
import unittest

import h5py
import numpy as np
from pyproj import CRS

from converter import Options, convert, inspect_nc


def fixture(path, kind):
    """Small AVIRIS-style projected reflectance or radiance with signed official GLT."""
    projected = kind == "reflectance"
    with h5py.File(path, "w") as h:
        h.attrs["processing_level"] = "L2A" if projected else "L1B"
        group = h.create_group(kind)
        g = group.create_dataset(kind, data=np.arange(24,dtype=np.int16).reshape(2,3,4))
        g[0,1,2] = -9999
        g.attrs["_FillValue"] = -9999
        g.attrs["scale_factor"] = .001
        g.attrs["add_offset"] = .1
        group.create_dataset("wavelength",data=[450.,750.]).attrs["units"]="nm"
        group.create_dataset("fwhm",data=[8.,8.]).attrs["units"]="nm"
        h.create_dataset("transverse_mercator",data=np.int8(0)).attrs["crs_wkt"] = CRS.from_epsg(32611).to_wkt()
        if projected:
            h.create_dataset("easting",data=400001.+np.arange(4)*2)
            h.create_dataset("northing",data=3800001.-np.arange(3)*2)
        else:
            h.create_dataset("lines",data=np.arange(3))
            h.create_dataset("samples",data=np.arange(4))
            lut = h.create_group("geolocation_lookup_table")
            lut.create_dataset("line",data=[[1,-2,0,3],[2,2,3,3],[3,2,1,1]])
            lut.create_dataset("sample",data=[[1,-3,0,4],[4,2,1,2],[3,1,4,2]])
            lut.create_dataset("easting",data=400001.+np.arange(4)*2)
            lut.create_dataset("northing",data=3800001.-np.arange(3)*2)


class ConversionTest(unittest.TestCase):
    def setUp(self):
        self.ctx = tempfile.TemporaryDirectory(prefix="aviris-test-")
        self.root = Path(self.ctx.name)

    def tearDown(self):
        self.ctx.cleanup()

    def test_reflectance_and_existing_output(self):
        p=self.root/"反射率.nc"
        fixture(p,"reflectance")
        info=inspect_nc(p)
        self.assertEqual(info["level"],"reflectance")
        result=convert(p,self.root/"产品", Options(report=True), lambda _:None)
        actual=np.fromfile(result,dtype="<f4").reshape(2,3,4)
        self.assertAlmostEqual(actual[1,2,3],.123,6)
        self.assertEqual(actual[0,1,2],-9999.)
        self.assertIn("reflectance scale factor = 1",result.with_suffix(".hdr").read_text())
        self.assertTrue(result.with_suffix(".json").is_file())
        with self.assertRaises(FileExistsError):
            convert(p,result.parent,Options(),lambda _:None)
        np.testing.assert_array_equal(np.fromfile(result,dtype="<f4"), actual.ravel())

    def test_signed_source_glt(self):
        p=self.root/"radiance.nc"
        fixture(p,"radiance")
        result=convert(p,self.root/"projected",Options(correction="none"),lambda _:None)
        ort=np.fromfile(result,dtype="<f4").reshape(2,3,4)
        self.assertAlmostEqual(ort[1,0,1],.118,6)
        self.assertEqual(ort[0,0,1],-9999.)
        self.assertEqual(ort[1,0,2],-9999.)
        native=convert(p,self.root/"native",Options(correction="none",use_glt=False),lambda _:None)
        self.assertAlmostEqual(np.fromfile(native,dtype="<f4").reshape(2,3,4)[1,0,1],.113,6)
        self.assertNotIn("map info",native.with_suffix(".hdr").read_text())

    def test_reject_wrong_level_and_correction(self):
        p=self.root/"reflectance.nc"
        fixture(p,"reflectance")
        with self.assertRaises(ValueError):
            convert(p,self.root/"reject",Options(level="radiance"),lambda _:None)
        with self.assertRaises(ValueError):
            convert(p,self.root/"reject",Options(correction="quac"),lambda _:None)
        self.assertFalse((self.root/"reject").exists())


class ExtendedConversionTest(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(prefix="aviris-v2-test-")
        self.root=Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_emit_and_metadata(self):
        p=self.root/"EMIT_L2A_RFL_fixture.nc"
        with h5py.File(p,"w") as h:
            h.attrs["instrument"]="EMIT"
            h.attrs["spatial_ref"]=CRS.from_epsg(4326).to_wkt()
            h.attrs["geotransform"]=[-118., .001, 0., 35.,0.,-.001]
            text="Curly {braces}, decimal comma,\nand a newline."
            h.attrs["history"]=text
            d=h.create_dataset("reflectance",data=np.array([
                [[1.,912.,0.,4.,5.,6.],[1.,912.,0.,-9999.,8.,6.]],
                [[3.,912.,0.,-9999.,9.,6.],[3.,912.,0.,-9999.,10.,6.]]
            ],dtype="float32"))
            d.attrs["_FillValue"]=-9999.
            d.attrs["band_names"]=np.array([b"keep_a",b"retired",b"blank",b"sparse",b"keep_b",b"manual"])
            d.attrs["default_bands"]=[5,1,5]
            d.attrs["solar_irradiance"]=[1,2,3,4,5,6]
            pg=h.create_group("sensor_band_parameters")
            pg.create_dataset("wavelengths",data=np.arange(6)*50+500).attrs["units"]="nm"
            pg.create_dataset("fwhm",data=[10.]*6).attrs["units"]="nm"
            pg.create_dataset("good_wavelengths",data=[1,0,1,1,1,1])
            ll=h.create_group("location")
            ll.create_dataset("lat",data=[[34.999,34.999],[34.998,34.998]])
            ll.create_dataset("lon",data=[[-118,-117.999],[-118,-117.999]])
            ll.create_dataset("glt_y",data=[[1,1,0],[2,2,0]])
            ll.create_dataset("glt_x",data=[[1,2,0],[1,2,0]])
            for axis,label in enumerate(("downtrack","crosstrack","bands")):
                d.dims[axis].label=label
        assert inspect_nc(p)["instrument"]=="EMIT"
        o=convert(p,self.root/"ort",Options(grid="ort",drop_bad=True,drop_empty=True,
            remove_bands="6",min_valid_percent=50.,report=True),lambda _:None)
        cube=np.fromfile(o,dtype="<f4").reshape(2,2,3)
        np.testing.assert_array_equal(cube[0],[[1,1,-9999],[3,3,-9999]])
        np.testing.assert_array_equal(cube[1],[[5,8,-9999],[9,10,-9999]])
        header=o.with_suffix(".hdr").read_text(encoding="ascii")
        self.assertIn("Geographic Lat/Lon",header)
        self.assertRegex(header,r"source band numbers = \{\s*1, 5")
        self.assertRegex(header,r"default bands = \{\s*2, 1, 2")
        self.assertRegex(header,r"solar irradiance = \{\s*1, 5")
        self.assertIn("keep_a",header)
        self.assertIn("keep_b",header)
        self.assertIn("nc location glt x source array",header)
        import base64, json
        words=re.findall(r"nc attr history part \d+ = \{([A-Za-z0-9+/=]+)\}",header)
        self.assertEqual(json.loads(base64.b64decode("".join(words))),text)
        result=json.loads(o.with_suffix(".json").read_text(encoding="utf-8"))
        self.assertEqual(set(result["removed_bands"]),{"2","3","4","6"})
        n=convert(p,self.root/"native",Options(grid="native"),lambda _:None)
        self.assertNotIn("map info",n.with_suffix(".hdr").read_text(encoding="ascii"))
        self.assertEqual(n.stat().st_size,2*2*6*4)

    def test_generic_cf_and_rotation(self):
        p=self.root/"other-cf.nc"
        with h5py.File(p,"w") as h:
            h.attrs["instrument"]="Test Spectrometer"
            d=h.create_dataset("scene_observations",data=np.arange(24,dtype="float64").reshape(2,3,4)+1)
            d.attrs["standard_name"]="surface_hemispherical_directional_reflectance_factor"
            d.attrs["grid_mapping"]="crs"
            crs=h.create_dataset("crs",data=np.int8(0))
            crs.attrs["spatial_ref"]=CRS.from_epsg(32611).to_wkt()
            crs.attrs["GeoTransform"]=[400000,1.6,1.2,3800000,1.2,-1.6]
            for i,key in enumerate(("band","row","column")):
                d.dims[i].label=key
            h.create_dataset("wavelengths",data=[.5,.6]).attrs["units"]="um"
            h.create_dataset("fwhm",data=[9.,9.,9.]).attrs["units"]="nm"
        info=inspect_nc(p)
        self.assertEqual(info["instrument"],"Test Spectrometer")
        self.assertTrue(info["notes"])
        result=convert(p,self.root/"ort",Options(grid="ort"),lambda _:None)
        text=result.with_suffix(".hdr").read_text(encoding="ascii")
        self.assertIn("rotation=36.869",text)
        self.assertIn("data type = 5",text)
        self.assertNotRegex(text,r"(?m)^fwhm =")
        self.assertIn("nc fwhm values",text)
        self.assertEqual(result.stat().st_size,2*3*4*8)

    def test_unsafe_forced_projection_is_rejected(self):
        p=self.root/"unreferenced.nc"
        fixture(p,"radiance")
        with h5py.File(p,"r+") as h:
            del h["geolocation_lookup_table"]
        with self.assertRaisesRegex(ValueError,"GLT"):
            convert(p,self.root/"rejected",Options(grid="ort",correction="none"),lambda _:None)
        self.assertFalse((self.root/"rejected").exists())


if __name__ == "__main__":
    unittest.main()


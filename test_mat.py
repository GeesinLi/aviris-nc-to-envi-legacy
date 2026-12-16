from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
from scipy.io import loadmat
from unittest.mock import patch

from envi_to_mat import export, parse


class TestMat(unittest.TestCase):
    def setUp(self):
        td = TemporaryDirectory()
        self.addCleanup(td.cleanup)
        self.root = Path(td.name)
        self.x = np.arange(90, dtype='f4').reshape(3, 5, 6)
        self.x[0,0,0] = -9999
        self.x[:,:,1] = 0
        self.x[:,:,2] = -.01
        self.x[0,1,2] = -.01000002
        self.x[:,:,3] = 17

    def build(self,layout='bsq',order=0):
        f = self.root/'scene.dat'
        axes = dict(bsq=(2,0,1),bil=(0,2,1),bip=(0,1,2))[layout]
        f.write_bytes(b'abcd'+self.x.transpose(axes).astype('>f4' if order else '<f4').tobytes())
        f.with_suffix('.hdr').write_text(f"""ENVI
samples = 5
lines = 3
bands = 6
interleave = {layout}
data type = 4
data ignore value = -9999
header offset = 4
byte order = {order}
bbl = {{1,1,1,1,0,1}}
wavelength units = Micrometers
wavelength = {{.41,.42,.43,.44,.45,.46}}
""")
        return f

    def test_layouts_and_labels(self):
        gt = np.arange(15,dtype='u1').reshape(3,5)
        lab = self.root/'label.png'
        Image.fromarray(gt).save(lab)
        for layout in ['bsq','bil','bip']:
            for order in [0,1]:
                f = self.build(layout,order)
                out = self.root/(layout+str(order))/'result.mat'
                info = export(parse([str(f),str(out),'--labels',str(lab)]),lambda _:None)
                self.assertEqual(info[0]['original_band_numbers'],[1,6])
                self.assertEqual(info[0]['wavelengths_nm'],[410,460])
                result = loadmat(out)
                np.testing.assert_equal(result['map'],gt)
                np.testing.assert_equal(result['data'],np.maximum(0,self.x[:,:,[0,5]]))

    def test_parts(self):
        f=self.build()
        out=self.root/'test.mat'
        with patch('envi_to_mat.MAX_BYTES',80):
            export(parse([str(f),str(out)]),lambda _:None)
        pieces=[loadmat(q) for q in sorted(self.root.glob('*.mat'))]
        self.assertEqual(len(pieces),2)
        self.assertFalse(any(p['map'].any() for p in pieces))
        np.testing.assert_equal(np.concatenate([p['data'] for p in pieces]),np.maximum(0,self.x[:,:,[0,5]]))

    def test_labels_wrong_size(self):
        f=self.build()
        lab=self.root/'label.tif'
        Image.fromarray(np.ones((5,3),dtype='u1')).save(lab)
        with self.assertRaises(ValueError):
            export(parse([str(f),str(self.root/'out.mat'),'--labels',str(lab)]))
        self.assertFalse(list(self.root.glob('*.mat')))


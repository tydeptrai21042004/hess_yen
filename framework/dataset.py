"""Load the extracted original dataset; legacy ZIP input is also accepted."""
from pathlib import Path
import hashlib
import io
import zipfile
import numpy as np
from PIL import Image
from methods.transforms import gray_watermark
from framework.attacks import TRAIN, TEST


def load(path='data', *, reference_decode=False):
    path = Path(path)
    hosts, wms = {}, {}
    def add(name, contents):
        p = Path(name)
        if p.suffix.lower() not in ('.bmp','.png','.jpg','.jpeg'):
            return
        if reference_decode:
            import cv2
            buf = np.frombuffer(contents, dtype=np.uint8)
            if p.parts[0] in ('host','host_train'):
                hosts[p.stem] = cv2.cvtColor(cv2.imdecode(buf, cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            elif p.parts[0] == 'watermark':
                wms[p.stem] = Image.fromarray(cv2.imdecode(buf, cv2.IMREAD_GRAYSCALE))
            return
        with Image.open(io.BytesIO(contents)) as image:
            if p.parts[0] in ('host','host_train'):
                hosts[p.stem] = np.asarray(image.convert('RGB'))
            elif p.parts[0] == 'watermark':
                wms[p.stem] = gray_watermark(image)
    if path.is_dir():
        for p in sorted(path.rglob('*')):
            if p.is_file(): add(p.relative_to(path).as_posix(),p.read_bytes())
    else:
        with zipfile.ZipFile(path) as z:
            for name in sorted(z.namelist()):
                if not name.endswith('/'): add(name,z.read(name))
    if set(hosts)!=TRAIN|TEST or len(wms)!=2 or any(a.shape!=(512,512,3) for a in hosts.values()):
        raise ValueError('Expected original 9 calibration + 13 test hosts and 2 watermark files')
    return hosts,wms


def fingerprint(path):
    p=Path(path); h=hashlib.sha256()
    for f in sorted(p.rglob('*')) if p.is_dir() else [p]:
        if f.is_file():
            h.update(str(f.relative_to(p) if p.is_dir() else f.name).encode());h.update(f.read_bytes())
    return h.hexdigest()


def load_color(path='data'):
    """Color payload is separate from the two original grayscale files."""
    p=Path(path);name='watermark_color/logo_img.png'
    if p.is_dir():raw=(p/name).read_bytes()
    else:
        with zipfile.ZipFile(p) as z:raw=z.read(name)
    with Image.open(io.BytesIO(raw)) as im:
        if im.size!=(512,512):raise ValueError('Expected original 512x512 color logo')
        return im.copy()

"""Read plate images (EXR, JPEG, PNG) through OpenImageIO.

Frames come back as half-float RGBA arrays covering the display window, with
row 0 at the top. EXR layers and parts are addressed by a layer id
"<part index>:<layer prefix>", for example "0:" (plain RGBA) or "1:diffuse".
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import OpenImageIO as oiio


@dataclass
class Layer:
    id: str          # "<part>:<prefix>"
    label: str       # what the artist sees
    channels: list[str]


@dataclass
class ImageInfo:
    width: int               # display window
    height: int
    data_window: tuple[int, int, int, int]     # x, y, w, h
    display_window: tuple[int, int, int, int]  # x, y, w, h
    layers: list[Layer] = field(default_factory=list)
    format: str = ""
    colorspace_hint: str = ""
    bit_depth: str = ""      # as 3DE shows it: "8-bit int (unsigned)", "16-bit float", ...


def _layers_of(inp: "oiio.ImageInput") -> list[Layer]:
    layers: list[Layer] = []
    parts = []
    si = 0
    while inp.seek_subimage(si, 0):
        parts.append(inp.spec())
        si += 1
    multi = len(parts) > 1
    for si, spec in enumerate(parts):
        groups: dict[str, list[str]] = {}
        for ch in spec.channelnames:
            prefix = ch.rsplit(".", 1)[0] if "." in ch else ""
            groups.setdefault(prefix, []).append(ch)
        part_name = spec.get_string_attribute("name") or f"part{si}"
        for prefix, chans in groups.items():
            label = prefix or "RGBA"
            if multi:
                label = f"{part_name} / {label}"
            layers.append(Layer(f"{si}:{prefix}", label, chans))
    return layers


_DEPTHS = {"uint8": "8-bit int (unsigned)", "int8": "8-bit int (signed)", "uint16": "16-bit int (unsigned)",
           "int16": "16-bit int (signed)", "uint32": "32-bit int (unsigned)", "half": "16-bit float",
           "float": "32-bit float", "double": "64-bit float"}


def probe(path: str) -> ImageInfo:
    inp = oiio.ImageInput.open(path)
    if inp is None:
        raise OSError(f"cannot open {path}: {oiio.geterror()}")
    try:
        spec = inp.spec()
        info = ImageInfo(
            width=spec.full_width or spec.width,
            height=spec.full_height or spec.height,
            data_window=(spec.x, spec.y, spec.width, spec.height),
            display_window=(spec.full_x, spec.full_y, spec.full_width or spec.width,
                            spec.full_height or spec.height),
            format=inp.format_name(),
            colorspace_hint=spec.get_string_attribute("oiio:ColorSpace"),
            bit_depth=_DEPTHS.get(str(spec.format), str(spec.format)),
        )
        info.layers = _layers_of(inp)
        return info
    finally:
        inp.close()


def _pick_rgba(names: list[str], prefix: str) -> list[int | None]:
    """Indices (within names) for R, G, B, A of a layer; None where absent."""
    def suffix(n: str) -> str:
        return n.rsplit(".", 1)[1] if "." in n else n

    own = [i for i, n in enumerate(names) if (n.rsplit(".", 1)[0] if "." in n else "") == prefix]
    by = {suffix(names[i]).lower(): i for i in own}
    rgb = [by.get(k) for k in ("r", "g", "b")]
    if any(i is None for i in rgb):
        alt = [by.get(k) for k in ("x", "y", "z")]
        if all(i is not None for i in alt):
            rgb = alt
        else:  # single-channel layer (Y, Z, depth...) shown as grey
            first = own[0] if own else 0
            rgb = [first, first, first]
    a = by.get("a")
    return rgb + [a]


def split_options(layer: str) -> tuple[str, dict]:
    """A layer id with the camera's import options after "|" (see footage_layer):
    "1:left|dw|eye=right|bw=0,1|g=2.2|s=0.1" -> ("1:left", {...})."""
    base, *opts = (layer or "").split("|")
    out: dict = {}
    for o in opts:
        k, _, v = o.partition("=")
        out[k] = v if _ else True
    return base, out


def footage_layer(cam, info: "ImageInfo | None" = None) -> str:
    """The layer id a camera's frames are read with: its layer plus its
    footage options (Image Type, OpenEXR / SXR Import, 8 Bit conversion)."""
    layer = getattr(cam, "layer", "") or ""
    opts = []
    if getattr(cam, "exr_import", "display_window") == "data_window" and (
            info is None or info.data_window != info.display_window):
        opts.append("dw")
    eye = getattr(cam, "sxr_import", "left")
    if eye == "right" and not layer:
        opts.append("eye=right")
    bw = tuple(getattr(cam, "bw_points", (0.0, 1.0)) or (0.0, 1.0))
    g, s = float(getattr(cam, "gamma_8bit", 1.0)), float(getattr(cam, "softclip", 0.0))
    if bw != (0.0, 1.0):
        opts.append(f"bw={float(bw[0]):g},{float(bw[1]):g}")
    if g != 1.0:
        opts.append(f"g={g:g}")
    if s > 0.0:
        opts.append(f"s={s:g}")
    it = getattr(cam, "image_type", "auto")
    if it not in ("auto", ""):
        opts.append(f"type={it}")
    return "|".join([layer] + opts) if opts else layer


def levels(img: np.ndarray, opts: dict) -> np.ndarray:
    """8 Bit conversion of a float frame: black / white points, softclip of the
    highlights, gamma (alpha untouched)."""
    if not any(k in opts for k in ("bw", "g", "s")):
        return img
    out = np.asarray(img, np.float32).copy()
    rgb = out[..., :3]
    if "bw" in opts:
        b, w = (float(x) for x in str(opts["bw"]).split(","))
        rgb = (rgb - b) / max(1e-6, w - b)
    s = float(opts.get("s", 0.0))
    if s > 0.0:                       # highlights above 1 - s roll off towards 1 instead of clipping
        k = 1.0 - s
        hi = rgb > k
        rgb = np.where(hi, k + s * (1.0 - np.exp(-(rgb - k) / max(s, 1e-6))), rgb)
    g = float(opts.get("g", 1.0))
    if g != 1.0:
        rgb = np.power(np.maximum(rgb, 0.0), 1.0 / max(0.05, g))
    out[..., :3] = rgb
    return out.astype(img.dtype)


def read(path: str, layer: str = "", proxy: int = 1) -> np.ndarray:
    """Read one frame as float16 RGBA (h, w, 4), display window, top row first.

    proxy > 1 shrinks the image by that integer factor with a box filter. A
    layer id may carry the camera's import options (``footage_layer``).
    """
    layer, opts = split_options(layer)
    if opts:
        if "eye" in opts and not layer:
            layer = _eye_layer(path, str(opts["eye"]))
        img = _read(path, layer, proxy, data_window=bool(opts.get("dw")), fmt=str(opts.get("type", "")))
        return levels(img, opts)
    return _read(path, layer, proxy)


def _eye_layer(path: str, eye: str) -> str:
    """SXR Import: the layer of the right (or left) view of a stereo EXR."""
    try:
        info = probe(path)
    except OSError:
        return ""
    for lay in info.layers:
        prefix = lay.id.partition(":")[2].lower()
        if eye in prefix.split(".") or prefix.endswith(eye) or prefix.startswith(eye) or eye in lay.label.lower():
            return lay.id
    return ""


# Footage: Image Type - the reader used whatever the file name says
READERS = {"openexr": "openexr", "sxr": "openexr", "dpx": "dpx", "cineon": "cineon", "tiff": "tiff",
           "jpeg": "jpeg", "png": "png"}


def _open(path: str, fmt: str = ""):
    name = READERS.get(fmt)
    if name:
        inp = oiio.ImageInput.create(name)
        if inp is not None and inp.open(path):
            return inp
    return oiio.ImageInput.open(path)


def _read(path: str, layer: str = "", proxy: int = 1, data_window: bool = False, fmt: str = "") -> np.ndarray:
    part = 0
    prefix = ""
    if layer:
        p, _, prefix = layer.partition(":")
        part = int(p or 0)
    inp = _open(path, fmt)
    if inp is None:
        raise OSError(f"cannot open {path}: {oiio.geterror()}")
    try:
        if not inp.seek_subimage(part, 0):
            raise OSError(f"{path} has no part {part}")
        spec = inp.spec()
        names = list(spec.channelnames)
        idx = _pick_rgba(names, prefix)
        used = [i for i in idx if i is not None]
        lo, hi = min(used), max(used) + 1
        data = inp.read_image(part, 0, lo, hi, oiio.HALF)
        if data is None:
            raise OSError(f"cannot read {path}: {inp.geterror()}")
    finally:
        inp.close()

    data = np.asarray(data, np.float16).reshape(spec.height, spec.width, hi - lo)
    rel = [-1 if i is None else i - lo for i in idx]

    fx, fy = spec.full_x, spec.full_y
    fw, fh = spec.full_width or spec.width, spec.full_height or spec.height
    whole = (spec.x, spec.y, spec.width, spec.height) == (fx, fy, fw, fh)
    if whole or data_window:          # OpenEXR Import: Data Window - the data window is the image
        return _assemble(data, rel, proxy)  # channel pick + shrink in one pass
    # Data window differs from the display window: place it, then shrink.
    out = _assemble(data, rel, 1)
    canvas = np.zeros((fh, fw, 4), np.float16)
    x0, y0 = spec.x - fx, spec.y - fy
    sx0, sy0 = max(0, -x0), max(0, -y0)
    dx0, dy0 = max(0, x0), max(0, y0)
    w = min(spec.width - sx0, fw - dx0)
    h = min(spec.height - sy0, fh - dy0)
    if w > 0 and h > 0:
        canvas[dy0:dy0 + h, dx0:dx0 + w] = out[sy0:sy0 + h, sx0:sx0 + w]
    return downsample(canvas, proxy)


def _native():
    try:
        from rexjaw import _core  # type: ignore[attr-defined]
    except ImportError:
        return None
    return _core if hasattr(_core, "assemble_rgba") else None


_CORE = _native()


def _assemble(data: np.ndarray, idx: list[int], factor: int) -> np.ndarray:
    """RGBA half image from chosen channels (-1 = absent), shrunk by factor."""
    if _CORE is not None:
        src = np.ascontiguousarray(data, np.float16).view(np.uint16)
        return _CORE.assemble_rgba(src, idx, int(factor)).view(np.float16)
    out = np.empty(data.shape[:2] + (4,), np.float16)
    for c, i in enumerate(idx):
        out[..., c] = data[..., i] if i >= 0 else (1.0 if c == 3 else 0.0)
    return _downsample_numpy(out, factor)


def downsample(img: np.ndarray, factor: int) -> np.ndarray:
    """Box-filter shrink by an integer factor (edges that don't fit are dropped)."""
    if factor <= 1:
        return img
    if _CORE is not None and img.dtype == np.float16 and img.shape[2] == 4:
        return _assemble(img, [0, 1, 2, 3], factor)
    return _downsample_numpy(img, factor)


def _downsample_numpy(img: np.ndarray, factor: int) -> np.ndarray:
    if factor <= 1:
        return img
    h, w = img.shape[0] // factor * factor, img.shape[1] // factor * factor
    v = img[:h, :w].astype(np.float32).reshape(h // factor, factor, w // factor, factor, img.shape[2])
    return v.mean(axis=(1, 3)).astype(np.float16)


def write(path: str, rgba: np.ndarray, half: bool = True) -> None:
    """Write an image (used by tests and tools). JPEG/PNG get 8-bit values."""
    rgba = np.ascontiguousarray(rgba)
    h, w, c = rgba.shape
    out = oiio.ImageOutput.create(path)
    if out is None:
        raise OSError(oiio.geterror())
    lower = path.lower()
    if lower.endswith(".exr"):
        fmt = oiio.HALF if half else oiio.FLOAT
    else:
        fmt = oiio.UINT8
    spec = oiio.ImageSpec(w, h, c, fmt)
    if not out.open(path, spec):
        raise OSError(out.geterror())
    src = rgba.astype(np.float32)
    if fmt == oiio.UINT8:
        src = np.clip(src, 0.0, 1.0)
    if not out.write_image(src):
        raise OSError(out.geterror())
    out.close()

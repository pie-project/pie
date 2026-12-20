"""
Multimodal input — ``pie:inferlet/media``.

The host decodes and resamples (``frames.Frames.decode``, ``resize``,
``crop``) and cuts a still a driver laid out into the bound model's patches
(:meth:`Image.from_frames`); what size a family reads a still at, and the
tokens its run is spelled with, are the driver's. A span's run enters the
sequence as the driver spells it, and the handle crosses again beside the
tokens at the run's offset (``ForwardPass.media(0, [(offset, img)])``)::

    still = frames.Frames.decode(png).resize(448, 448, frames.Filter.BICUBIC)
    img = media.Image.from_frames(still)
    head = model.encode("Describe: ") + [vision_start]
    toks = head + [image_pad] * img.token_count() + [vision_end]
    fwd.media(0, [(len(head), img)])
"""

from __future__ import annotations

from dataclasses import dataclass

from componentize_py_types import Err as _WitErr
from wit_world.imports import blob as _blob
from wit_world.imports import media as _media


class MediaError(Exception):
    """A medium the host could not read, or a still it could not cut."""


@dataclass(frozen=True)
class MergedGrid:
    t: int
    h: int
    w: int


class _Span:
    __slots__ = ("_inner",)

    def __init__(self, inner) -> None:
        self._inner = inner

    @property
    def handle(self):
        """The WIT resource, for ``ForwardPass.media``."""
        return self._inner

    def digest(self) -> bytes:
        return bytes(self._inner.digest())


class Image(_Span):
    def token_count(self) -> int:
        """The rows of the span's run."""
        return self._inner.token_count()

    def position_span(self) -> int:
        return self._inner.position_span()

    @classmethod
    def from_frames(cls, frames) -> "Image":
        """One still, cut as it is: a size the bound model's patches and
        blocks do not divide is refused."""
        try:
            return cls(_media.Image.from_frames(frames.handle))
        except _WitErr as e:
            raise MediaError(f"image: {e.value}") from None

    def grid(self) -> MergedGrid:
        g = self._inner.grid()
        return MergedGrid(g.t, g.h, g.w)


class Audio(_Span):
    @classmethod
    def decode(cls, data: "bytes | _blob.Blob") -> "Audio":
        """Encoded audio (WAV), decoded on the host; a blob where it is."""
        if not isinstance(data, _blob.Blob):
            data = _blob.Blob.from_bytes(bytes(data), "")
        try:
            return cls(_media.Audio.decode(data))
        except _WitErr as e:
            raise MediaError(f"audio: {e.value}") from None

    def mels(self) -> int:
        """Its log-mel bands."""
        return self._inner.mels()

    def frames(self) -> int:
        """Its log-mel frames, one a hop."""
        return self._inner.frames()

    def seconds(self) -> float:
        """Its length in seconds."""
        return self._inner.seconds()

"""journal_style.py — global top-journal (Nature-style) figure theme.

Importing this module patches matplotlib for the whole process:
  * Arial typography at journal point sizes (labels 9 pt, titles 10 pt)
  * NPG (Nature Publishing Group) colour palette as the default cycle
  * thin open ticks, no top/right spines, frameless legends
  * every Figure.savefig() is intercepted to (a) remap the portfolio's
    legacy ad-hoc hex colours onto the Nature palette, (b) use Arial
    on all text, (c) guarantee a title derived from the figure filename when
    the module set none, and (d) save with a tight bounding box.

Idempotent: importing twice or importing from several modules is safe.
"""

from __future__ import annotations

import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402,F401
from matplotlib import cycler  # noqa: E402
from matplotlib.figure import Figure  # noqa: E402

# Okabe-Ito colour-blind-safe palette (matches paper/make_paper_figures)
NPG = ["#0072B2", "#E69F00", "#009E73", "#56B4E9", "#D55E00", "#CC79A7", "#8B5CF6", "#64748B"]

# legacy portfolio colours -> Okabe-Ito equivalents
_REMAP = {
    "#2d7ff9": "#0072B2",
    "#4285f4": "#0072B2",
    "#2563eb": "#0072B2",
    "#3b82f6": "#0072B2",
    "#6366f1": "#0072B2",
    "#b45309": "#E69F00",
    "#e8a33d": "#E69F00",
    "#f59e0b": "#E69F00",
    "#fbbf24": "#E69F00",
    "#d97706": "#E69F00",
    "#fb923c": "#E69F00",
    "#10b981": "#009E73",
    "#059669": "#009E73",
    "#22c55e": "#009E73",
    "#14b8a6": "#009E73",
    "#8b5cf6": "#8B5CF6",
    "#7c3aed": "#8B5CF6",
    "#a78bfa": "#8B5CF6",
    "#92400e": "#8B5CF6",
    "#ef4444": "#D55E00",
    "#dc2626": "#D55E00",
    "#b91c1c": "#D55E00",
    "#f87171": "#E69F00",
    "#ec4899": "#D55E00",
    "#f97316": "#D55E00",
    "#0ea5e9": "#56B4E9",
    "#0891b2": "#56B4E9",
    "#06b6d4": "#56B4E9",
    "#93c5fd": "#56B4E9",
    "#bfdbfe": "#56B4E9",
    "#9ca3af": "#64748B",
    "#6b7280": "#64748B",
    "#64748b": "#64748B",
    "#94a3b8": "#64748B",
    "#d1d5db": "#64748B",
    "#a3a3a3": "#64748B",
    "#999999": "#64748B",
    "#111827": "#1a1a1a",
    "#374151": "#4d4d4d",
    "#4b5563": "#4d4d4d",
    "#7f1d1d": "#8B5CF6",
}

_FONTS = ["Arial", "DejaVu Sans"]

matplotlib.rcParams.update({
    "figure.dpi": 150,
    "savefig.dpi": 600,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02,
    "font.family": "sans-serif",
    "font.sans-serif": _FONTS,
    "font.size": 9,
    "axes.titlesize": 10,
    "axes.titleweight": "regular",
    "axes.titlepad": 6,
    "axes.labelsize": 9,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.prop_cycle": cycler(color=NPG),
    "axes.grid": False,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "xtick.direction": "out",
    "ytick.direction": "out",
    "xtick.major.size": 3,
    "xtick.major.width": 0.6,
    "ytick.major.size": 3,
    "ytick.major.width": 0.6,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "legend.handlelength": 1.4,
    "lines.linewidth": 1.3,
    "lines.markersize": 3.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "svg.fonttype": "none",
})


def _remap(c):
    """Map one legacy colour to the Okabe-Ito palette."""
    if isinstance(c, str):
        key = c.lower()
        if len(key) == 9 and key.startswith("#"):      # #RRGGBBAA
            key = key[:7]
        if key in _REMAP:
            return _REMAP[key]
    return c


def _remap_color_value(old):
    """Remap a colour given as hex string, RGBA tuple/list or ndarray."""
    if isinstance(old, str):
        return _remap(old)
    import numpy as np
    try:
        arr = np.asarray(old, dtype=float)
    except Exception:
        return old
    if arr.ndim == 1 and arr.size in (3, 4):
        hexv = matplotlib.colors.to_hex(np.clip(arr, 0, 1))
        new = _remap(hexv)
        rgba = matplotlib.colors.to_rgba(new, alpha=arr[3] if arr.size == 4 else 1.0)
        return tuple(rgba)
    if arr.ndim == 2 and arr.shape[1] in (3, 4):
        return np.array([_remap_color_value(row) for row in arr])
    if isinstance(old, (list, tuple)) and len(old) > 0 and hasattr(old[0], "__len__"):
        return [_remap_color_value(x) for x in old]
    return old


def _remap_artist(a):
    """Remap all colour properties of a matplotlib artist."""
    for getter, setter in (("get_color", "set_color"),
                           ("get_facecolor", "set_facecolor"),
                           ("get_edgecolor", "set_edgecolor")):
        try:
            old = getattr(a, getter)()
            new = _remap_color_value(old)
            if new is not old:
                getattr(a, setter)(new)
        except Exception:
            pass


def _pretty_title(stem: str) -> str:
    """Derive a human-readable title from a figure file stem."""
    s = stem
    import re as _re
    m = _re.match(r"fig[_-]?(\d+)[-_]?(.*)", s)
    if m:
        return f"Figure {m.group(1)} | {m.group(2).replace('_', ' ').strip().title()}"
    return s.replace("_", " ").strip().title()


def _style_figure(fig: Figure, fname) -> None:
    """Apply the journal style and palette remap to a figure before saving."""
    try:
        stem = pathlib.Path(str(fname)).stem
    except Exception:
        stem = ""

    for ax in fig.axes:
        # guarantee a title when the module set none (single-panel figures)
        has_title = any(ax.get_title(loc=loc)
                        for loc in ("left", "center", "right"))
        if not has_title and len(fig.axes) == 1 \
                and getattr(fig, "_suptitle", None) is None and stem:
            ax.set_title(_pretty_title(stem))
        # colour remap across every artist family
        for group in (ax.lines, ax.collections, ax.patches, ax.containers):
            for artist in group:
                if hasattr(artist, "__iter__"):
                    for child in artist:
                        _remap_artist(child)
                else:
                    _remap_artist(artist)
        # typography
        for t in ax.findobj(matplotlib.text.Text):
            try:
                t.set_fontfamily(_FONTS)
            except Exception:
                pass
        leg = ax.get_legend()
        if leg is not None:
            leg.set_frame_on(False)
            for t in leg.get_texts():
                t.set_fontsize(8)
            handles = getattr(leg, "legend_handles", None) or \
                getattr(leg, "legendHandles", []) or []
            for h in handles:
                _remap_artist(h)
        # spines / ticks
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for s in ax.spines.values():
            s.set_linewidth(0.6)
        ax.tick_params(direction="out", length=3, width=0.6, labelsize=8)
        ax.set_facecolor("white")

    for t in fig.findobj(matplotlib.text.Text):
        try:
            t.set_fontfamily(_FONTS)
        except Exception:
            pass
    for leg in fig.legends:
        handles = getattr(leg, "legend_handles", None) or \
            getattr(leg, "legendHandles", []) or []
        for h in handles:
            _remap_artist(h)
    fig.patch.set_facecolor("white")
    try:
        fig.tight_layout(pad=0.4)
    except Exception:
        pass


if not getattr(Figure, "_journal_patched", False):
    _orig_savefig = Figure.savefig

    def _journal_savefig(self, fname, *args, **kwargs):
        """Patched Figure.savefig that applies the journal style first."""
        try:
            _style_figure(self, fname)
        except Exception:
            pass
        kwargs.setdefault("bbox_inches", "tight")
        kwargs.setdefault("pad_inches", 0.02)
        return _orig_savefig(self, fname, *args, **kwargs)

    Figure.savefig = _journal_savefig
    Figure._journal_patched = True

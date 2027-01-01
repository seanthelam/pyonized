"""Figures. Each function draws on ``ax`` (or a new figure) and returns the axes."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm, TwoSlopeNorm

from .diagnostics import bpt, kauffmann03, kewley01, kewley01_sii
from .lines import get_line

__all__ = ["plot_sightline", "plot_spectrum", "plot_map", "plot_slice", "plot_bpt", "plot_reconstruction"]

COLORS = ("#257de0", "#f47230", "#00b894")  # distinguishable under colour-vision deficiency
MUTED, INK = "#9c9c9c", "#666666"
SEQUENTIAL = LinearSegmentedColormap.from_list(
    "pyonized_blue", ["#f4f9ff", "#cce3fd", "#84b9f3", "#338ced", "#1b64be", "#0e3d7e"]
)
DIVERGING = LinearSegmentedColormap.from_list(
    "pyonized_diverging", ["#0e3d7e", "#338ced", "#efefef", "#ec4647", "#8a1d1e"]
)


def _mesh(ax, x, y, values, **kwargs):
    ax.set_facecolor("#dddddd")  # missing data
    return ax.pcolormesh(x, y, np.ma.masked_invalid(values), rasterized=True, **kwargs)


def _style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#ebebeb", lw=0.6)
    ax.set_axisbelow(True)
    return ax


def _norm(values, log, center, vmin, vmax):
    good = values[np.isfinite(values) & ((values > 0) if log else True)]
    if good.size == 0:
        raise ValueError("nothing to plot: no finite values")
    if center is not None:
        half = max(abs(x - center) for x in (good.min() if vmin is None else vmin,
                                             good.max() if vmax is None else vmax)) or 1.0
        return TwoSlopeNorm(center, center - half, center + half)
    lo = good.min() if vmin is None else vmin
    hi = good.max() if vmax is None else vmax
    if log:
        return LogNorm(max(lo, hi * 1e-4) if vmin is None else lo, hi)
    return plt.Normalize(lo, hi)


def plot_sightline(result, line="Ha", pixel=0, axes=None):
    """Extinction, emission per cell, and accumulated intensity against distance."""
    grid = result.grid
    if axes is None:
        _, axes = plt.subplots(3, 1, figsize=(7, 7), sharex=True, layout="constrained")
    kpc, edges = grid.centers / 1e3, grid.edges / 1e3
    axes[0].plot(edges, np.r_[0, np.cumsum(result.a_v[pixel])], color=INK, lw=2)
    axes[0].set_ylabel("$A_V$ to distance (mag)")
    for observed, color, name in ((False, COLORS[0], "intrinsic"), (True, COLORS[1], "observed")):
        cells = result.cells(line, observed)[pixel]
        axes[1].plot(kpc, cells / (grid.widths / 1e3), color=color, lw=2, label=name)
        axes[2].plot(edges, np.r_[0, np.cumsum(cells)], color=color, lw=2, label=name)
    label = get_line(line).label
    axes[1].set_ylabel(f"{label} (R / kpc)")
    axes[2].set_ylabel(f"{label} within distance (R)")
    axes[2].set_xlabel("Distance (kpc)")
    axes[1].legend(frameon=False)
    axes[0].set_title(f"l = {grid.l[pixel]:.1f}°, b = {grid.b[pixel]:.1f}°", loc="left")
    for ax in axes:
        _style(ax)
    return axes


def plot_spectrum(result, line="Ha", velocity_edges=None, pixel=0, ax=None):
    """Intrinsic and observed line profile of one direction."""
    ax = ax or plt.subplots(figsize=(7, 3.5), layout="constrained")[1]
    edges = np.linspace(-150, 150, 151) if velocity_edges is None else np.asarray(velocity_edges, float)
    for observed, color, name in ((False, COLORS[0], "intrinsic"), (True, COLORS[1], "observed")):
        spec = result.spectrum(line, edges, observed).reshape(result.grid.npix, -1)[pixel]
        ax.stairs(spec, edges, color=color, lw=2, label=name)
    ax.set(xlabel="LSR velocity (km/s)", ylabel=f"{get_line(line).label} (R / km s$^{{-1}}$)")
    ax.legend(frameon=False)
    return _style(ax)


def plot_map(grid, values, label="", log=False, center=None, vmin=None, vmax=None, ax=None):
    """A sky map: Mollweide for HEALPix grids, a rectangle for patches.

    ``center`` switches to a diverging scale around that value.
    """
    values = np.asarray(values, float)
    norm = _norm(values, log, center, vmin, vmax)
    cmap = SEQUENTIAL if center is None else DIVERGING
    if grid.kind == "healpix":
        import astropy.units as u
        from astropy_healpix import HEALPix

        ax = ax or plt.subplots(figsize=(9, 5), subplot_kw=dict(projection="mollweide"), layout="constrained")[1]
        lon, lat = np.linspace(-180, 180, 721), np.linspace(-90, 90, 361)
        x, y = 0.5 * (lon[1:] + lon[:-1]), 0.5 * (lat[1:] + lat[:-1])
        xx, yy = np.meshgrid(x, y)
        pix = HEALPix(grid.nside, order="ring").lonlat_to_healpix(-xx * u.deg, yy * u.deg)
        mesh = _mesh(ax, np.radians(lon), np.radians(lat), values[pix], norm=norm, cmap=cmap)
        ticks = np.arange(-120, 121, 60)
        ax.set_xticks(np.radians(ticks), [f"{-t % 360}°" for t in ticks], color=INK, fontsize=8)
        ax.tick_params(axis="y", labelsize=8, labelcolor=INK)
        ax.grid(color="#9c9c9c", lw=0.3)
    elif grid.kind == "patch":
        ax = ax or plt.subplots(figsize=(6.5, 5), layout="constrained")[1]
        l, b = grid.reshape(grid.l)[0], grid.reshape(grid.b)[:, 0]
        mesh = _mesh(ax, l, b, values.reshape(grid.shape), norm=norm, cmap=cmap, shading="nearest")
        ax.invert_xaxis()
        ax.set_aspect(1 / max(np.cos(np.radians(b.mean())), 0.05))  # equal angles on the sky
        ax.set(xlabel="Galactic longitude (deg)", ylabel="Galactic latitude (deg)")
    else:
        raise ValueError("plot_map needs a patch or healpix grid")
    plt.colorbar(mesh, ax=ax, label=label, shrink=0.8, extend="neither",
                 orientation="horizontal" if grid.kind == "healpix" else "vertical")
    return ax


def plot_slice(grid, cells, label="", log=False, center=None, vmin=None, vmax=None, ax=None):
    """Top-down view of a ``(npix, ndist)`` cell quantity on a :meth:`Grid.slice`."""
    if grid.kind != "slice":
        raise ValueError("plot_slice needs a grid made with Grid.slice")
    ax = ax or plt.subplots(figsize=(6, 5), layout="constrained")[1]
    step = grid.l[1] - grid.l[0]
    l = np.radians(np.r_[grid.l - step / 2, grid.l[-1] + step / 2])
    r = grid.edges / 1e3 * np.cos(np.radians(grid.b[0]))
    x, y = r * np.cos(l)[:, None], r * np.sin(l)[:, None]
    cells = np.asarray(cells, float)
    mesh = ax.pcolormesh(x, y, np.ma.masked_invalid(cells), norm=_norm(cells, log, center, vmin, vmax),
                         cmap=SEQUENTIAL if center is None else DIVERGING, rasterized=True)
    ax.plot(0, 0, marker="o", color="#191919", ms=5, ls="none")
    ax.annotate("Sun", (0, 0), xytext=(5, 5), textcoords="offset points", fontsize=8)
    ax.set(xlabel="x toward Galactic centre (kpc)", ylabel="y toward l = 90° (kpc)", aspect="equal")
    plt.colorbar(mesh, ax=ax, label=label, shrink=0.8)
    return ax


def plot_bpt(result, kind="nii", corrected=False, max_points=300, ax=None):
    """Sightlines on a BPT diagram, joined from intrinsic to observed.

    ``corrected=True`` shows observed values after the Balmer screen correction
    (using the true intrinsic decrement). What remains is due to geometry.
    """
    if kind not in ("nii", "sii"):
        raise ValueError("kind must be 'nii' or 'sii'")
    ax = ax or plt.subplots(figsize=(6, 5.5), layout="constrained")[1]
    key = f"{kind}_ha"
    start, end = bpt(result, observed=False), bpt(result, observed=True)
    name = "observed through 3D dust"
    if corrected:
        from .diagnostics import _bpt_from_maps, screen_correct

        end, name = _bpt_from_maps(screen_correct(result, "true")[0]), "after screen correction"
    x0, y0, x1, y1 = (np.ravel(a) for a in (start[key], start["oiii_hb"], end[key], end["oiii_hb"]))
    ok = np.flatnonzero(np.isfinite(x0 + y0 + x1 + y1))
    if ok.size == 0:
        raise ValueError("no sightline has all the BPT lines")
    if ok.size > max_points:
        ok = np.random.default_rng(0).choice(ok, max_points, replace=False)
    ax.plot([x0[ok], x1[ok]], [y0[ok], y1[ok]], color=MUTED, lw=0.6, alpha=0.6, zorder=1)
    for x, y, color, text in ((x0, y0, COLORS[0], "intrinsic"), (x1, y1, COLORS[1], name)):
        ax.scatter(x[ok], y[ok], s=22, color=color, edgecolor="white", lw=0.4, label=text, zorder=2)
    xs = np.linspace(-2, 0.45, 300)
    curves = [(kewley01, "-", "Kewley+01"), (kauffmann03, "--", "Kauffmann+03")] if kind == "nii" else [
        (kewley01_sii, "-", "Kewley+01")]
    xlim = (min(x0[ok].min(), x1[ok].min()) - 0.25, max(x0[ok].max(), x1[ok].max()) + 0.35)
    ylim = (min(y0[ok].min(), y1[ok].min()) - 0.25, max(y0[ok].max(), y1[ok].max()) + 0.5)
    for curve, style, text in curves:
        ys = curve(xs)
        ax.plot(xs[np.isfinite(ys)], ys[np.isfinite(ys)], color=INK, ls=style, lw=1, label=text)
    num = "[N II] 6583" if kind == "nii" else "[S II] 6716+6731"
    ax.set(xlim=xlim, ylim=ylim, xlabel=f"log {num} / H$\\alpha$", ylabel=r"log [O III] 5007 / H$\beta$")
    ax.legend(frameon=False, fontsize=8)
    return _style(ax)


def plot_reconstruction(reconstruction, truth=None, pixel=0, axes=None):
    """Recovered emission on one sightline, and how much the data determined."""
    rec, grid = reconstruction, reconstruction.grid
    if axes is None:
        _, axes = plt.subplots(2, 1, figsize=(7, 5.5), sharex=True, layout="constrained",
                               height_ratios=[2, 1])
    kpc = grid.centers / 1e3
    per_kpc = 1e3 / grid.widths
    std = rec.log_scale_std[pixel]
    best = rec.emission[pixel] * per_kpc * np.exp(-0.5 * std**2)  # mean to median
    axes[0].fill_between(kpc, best * np.exp(-std), best * np.exp(std), color=COLORS[0], alpha=0.2, lw=0,
                         label="68% interval")
    axes[0].plot(kpc, best, color=COLORS[0], lw=2, label="recovered (median)")
    axes[0].plot(kpc, best * np.exp(-rec.log_scale[pixel]), color=MUTED, lw=1.5, ls="--", label="prior")
    if truth is not None:
        axes[0].plot(kpc, np.asarray(truth)[pixel] * per_kpc, color=COLORS[1], lw=2, label="truth")
    axes[0].set(ylabel="Intrinsic emission (R / kpc)", yscale="log")
    axes[0].legend(frameon=False, fontsize=8)
    axes[1].plot(kpc, rec.information[pixel], color=INK, lw=2)
    axes[1].set(ylim=(0, 1), xlabel="Distance (kpc)", ylabel="Information\n(0 prior, 1 data)")
    for ax in axes:
        _style(ax)
    return axes

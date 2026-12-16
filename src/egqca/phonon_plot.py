"""Phonon postprocessing without additional force evaluations."""
import json
import math
import re
from pathlib import Path

import numpy as np
from ase.io import read
from ase.phonons import Phonons


def phonon_bands_from_cache(cache_dir, path="GMKG", npoints=300,
                            special_points=None, pbc=(True, True, False)):
    """Return an ASE BandStructure in eV from saved displacement forces."""
    from .ml import PHONON_READ_DEFAULTS
    cache = Path(cache_dir)
    info = json.loads((cache / "phonon_info.json").read_text())
    atoms = read(cache / info["equilibrium"])
    ph = Phonons(atoms, calc=None, supercell=tuple(info["supercell"]),
                 delta=info["delta"], name=str(cache / info["force_cache"]))
    ph.read(**{**PHONON_READ_DEFAULTS, **info.get("read", {})})
    bp = atoms.cell.bandpath(path=path, npoints=npoints,
                            special_points=special_points, pbc=pbc)
    return ph.get_band_structure(bp)


def _sort_key(path):
    return [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", path.name)]


def plot_phonons_from_cache(folder, path="GMKG", npoints=300,
                            kpts=(40, 40, 1), npts=2000, width=0.0002,
                            ncols=11, dpi=300, special_points=None,
                            pbc=(True, True, False)):
    """Generate combined dispersion/DOS and DOS-only PNGs from complete caches."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    from .ml import phonon_dos_from_cache

    folder = Path(folder)
    caches = sorted(folder.glob("*_cache"), key=_sort_key)
    if not caches:
        raise ValueError(f"No phonon caches in {folder}")
    if ncols < 1:
        raise ValueError("ncols must be positive")
    ncols = min(ncols, len(caches))
    nrows = math.ceil(len(caches) / ncols)
    bands_dir = folder / "bands"
    plots_dir = folder / "plots"
    bands_dir.mkdir(exist_ok=True)
    plots_dir.mkdir(exist_ok=True)
    fig = Figure(figsize=(3.5*ncols, 4*nrows))
    FigureCanvasAgg(fig)
    grid = fig.add_gridspec(nrows, ncols, wspace=.35, hspace=.35)
    dosfig = Figure(figsize=(2.8*ncols, 3*nrows))
    FigureCanvasAgg(dosfig)
    dg = dosfig.add_gridspec(nrows, ncols, wspace=.35, hspace=.35)
    axes, daxes = [], []
    lo, hi = np.inf, -np.inf
    for i, cache in enumerate(caches):
        cid = cache.name.removesuffix("_cache")
        bs = phonon_bands_from_cache(cache, path, npoints, special_points, pbc)
        x, ticks, labels = bs.path.get_linear_kpoint_axis()
        labels = [r"$\Gamma$" if label == "G" else label for label in labels]
        b = bs.energies[0]
        dos = phonon_dos_from_cache(cache, kpts=kpts, npts=npts, width=width)
        e, w = dos.get_energies(), dos.get_weights()
        np.savetxt(bands_dir / f"{cid}.bands", np.column_stack((x, b)),
                   header="Path distance (1/Angstrom), phonon energies (eV)")
        np.savetxt(bands_dir / f"{cid}.dos", np.column_stack((e, w)),
                   header="Energy(eV) DOS")
        b, e, w = b*1000, e*1000, w/1000
        lo, hi = min(lo, b.min(), e.min()), max(hi, b.max(), e.max())
        row, col = divmod(i, ncols)
        sub = grid[row, col].subgridspec(1, 2, width_ratios=[3, 1], wspace=.04)
        a = fig.add_subplot(sub[0, 0])
        d = fig.add_subplot(sub[0, 1], sharey=a)
        a.plot(x, b, color="black", lw=.6)
        a.set_xticks(ticks, labels)
        a.set_xlim(x[0], x[-1])
        for t in ticks:
            a.axvline(t, color="gray", lw=.5)
        a.set_title(cid)
        d.fill_betweenx(e, 0, w, color="steelblue", alpha=.4)
        d.plot(w, e, color="steelblue", lw=.7)
        d.set_xticks([])
        d.tick_params(labelleft=False, left=False)
        d.set_xlabel("DOS")
        if col == 0:
            a.set_ylabel("Phonon energy (meV)")
        else:
            a.tick_params(labelleft=False)
        for ax in (a, d):
            ax.axhline(0, color="red", ls="--", lw=.7)
        axes.append(a)
        da = dosfig.add_subplot(dg[row, col])
        da.plot(e, w, color="black", lw=.7)
        da.fill_between(e, 0, w, color="steelblue", alpha=.3)
        da.axvline(0, color="red", ls="--", lw=.7)
        da.set_title(cid)
        da.set_xlabel("Energy (meV)")
        da.set_ylim(bottom=0)
        daxes.append(da)
    margin = .03 * (hi-lo)
    for ax in axes:
        ax.set_ylim(lo-margin, hi+margin)
    for ax in daxes:
        ax.set_xlim(lo-margin, hi+margin)
    outputs = (plots_dir / "phonon_bands_all.png", plots_dir / "phonon_dos_all.png")
    for f, target in zip((fig, dosfig), outputs):
        f.savefig(target, dpi=dpi, bbox_inches="tight")
    return outputs

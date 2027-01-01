Installing
==========

pyonized needs Python 3.10 or later::

    git clone https://github.com/Deech08/pyonized.git
    cd pyonized
    pip install -e ".[test,notebooks]"

3D dust maps
------------

On Linux and macOS::

    pip install -e ".[dustmaps]"

On Windows, ``dustmaps`` cannot install normally because it requires ``healpy``,
which has no Windows build. Install it without that dependency::

    pip install --no-deps dustmaps
    pip install h5py requests tqdm progressbar2 six

pyonized then supplies the few functions ``dustmaps`` needs from
``astropy-healpix``.

Next, choose where the maps go and download one. They are several gigabytes::

    from dustmaps.config import config
    config["data_dir"] = "/path/to/maps"

    import pyonized as py
    py.MapDust.fetch("edenhofer2023")

On Windows, import ``pyonized`` and call ``MapDust`` rather than importing the
``dustmaps`` query classes yourself. ``dustmaps.config`` is safe to import directly.

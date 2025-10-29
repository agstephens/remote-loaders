"""Utility helpers extracted from the notebook

Provides:
- cf_loader(paths, **kwargs): wrapper around cf.read with selection attempts and xarray fallback
- ordered_slice(coord_da, start, stop): create correctly-ordered slices for ascending/descending coordinates
- plot_uk_with_xarray(sample_path, varname=None, uk_lat=(49,61), uk_lon=(-8,2)): xarray-based UK plotting helper
"""
# Consolidated imports (optional libraries are imported safely)
import os
import tempfile
import shutil
import hashlib
import requests
import json
from base64 import b64encode
import string as _string
from datetime import datetime, timedelta
from itertools import product

try:
    import xarray as xr
except Exception:
    xr = None

try:
    import numpy as np
except Exception:
    np = None

try:
    import matplotlib.pyplot as plt
except Exception:
    plt = None

try:
    import cf
except Exception:
    cf = None


def get_ceda_access_token(username):
    "Retrieves a CEDA access token from the CEDA API."
    url = "https://services.ceda.ac.uk/api/token/create/"
    password = os.environ.get("CEDA_PASSWORD", "") or input("Tell me your password:")
    basic_token = b64encode(f"{username}:{password}".encode('utf-8')).decode("ascii")
    headers = {"Authorization": f'Basic {basic_token}'}
    response = requests.request("POST", url, headers=headers)

    # If successful, this will return a JSON response containing the token
    response_data = json.loads(response.text)
    
    if response.status_code == 200:
        token = response_data["access_token"]
    else:
        raise Exception("Could not get access token!")
    
    return token


def cf_loader(paths, **kwargs):
    """Load files with cf.read, trying a few selection signatures.

    If selection cannot be passed to cf.read directly it raises an exception.
    """
    sel = kwargs.pop('sel', None)
    # rely on top-level imports (cf and xr may be None if not installed)
    if cf is None:
        raise ImportError('cf-python (cf) is not available')

    if isinstance(paths, (str, bytes)):
        paths_iter = [paths]
    else:
        paths_iter = list(paths)

    if not sel:
        try:
            return cf.read(paths_iter)
        except Exception:
            try:
                return cf.read(paths_iter[0])
            except Exception:
                raise

    # try several common signatures
    try_signatures = [
        lambda: cf.read(paths_iter, **sel),
        lambda: cf.read(paths_iter, constraints=sel),
        lambda: cf.read(paths_iter, select=sel),
        lambda: cf.read(paths_iter, subset=sel),
    ]
    for fn in try_signatures:
        try:
            return fn()
        except Exception:
            continue

    # If we reach here, none of the direct signatures worked, so raise an exception
    raise ValueError('Could not apply selection to cf.read with any known signature')


def ordered_slice(coord_da, start, stop):
    """Return a slice(start, stop) ordered according to coord_da ordering."""
    try:
        vals = coord_da.values
        if getattr(vals, 'size', 0) == 0:
            return slice(start, stop)
        first = float(vals.flat[0])
        last = float(vals.flat[-1])
        if first <= last:
            return slice(start, stop)
        else:
            return slice(stop, start)
    except Exception:
        return slice(start, stop)


def plot_uk_with_xarray(sample_path, varname=None, uk_lat=(49, 61), uk_lon=(-8, 2)):
    """Plot UK subset from a NetCDF file using xarray, handling descending coords.

    Displays a matplotlib plot inline (Jupyter).
    """
    # rely on top-level imports
    if xr is None:
        raise ImportError('xarray is not available')
    if np is None:
        raise ImportError('numpy is not available')
    if plt is None:
        raise ImportError('matplotlib is not available')

    ds = xr.open_dataset(sample_path, decode_coords='all')
    try:
        if varname is None:
            varname = list(ds.data_vars)[0]
        da = ds[varname]
        # choose lat/lon coord names
        lat_names = [n for n in ('latitude', 'lat', 'y') if n in ds.coords]
        lon_names = [n for n in ('longitude', 'lon', 'x') if n in ds.coords]
        if lat_names and lon_names:
            latn, lonn = lat_names[0], lon_names[0]
            lat_slice = ordered_slice(ds.coords[latn], uk_lat[0], uk_lat[1])
            lon_slice = ordered_slice(ds.coords[lonn], uk_lon[0], uk_lon[1])
            try:
                da_sub = da.sel({latn: lat_slice, lonn: lon_slice})
            except Exception:
                # fallback to index-based mask
                lat_vals = ds.coords[latn].values
                lon_vals = ds.coords[lonn].values
                lat_mask = (lat_vals >= min(uk_lat)) & (lat_vals <= max(uk_lat))
                lon_mask = (lon_vals >= min(uk_lon)) & (lon_vals <= max(uk_lon))
                if lat_mask.any() and lon_mask.any():
                    lat_idx = np.where(lat_mask)[0]
                    lon_idx = np.where(lon_mask)[0]
                    da_sub = da.isel({latn: slice(lat_idx.min(), lat_idx.max() + 1), lonn: slice(lon_idx.min(), lon_idx.max() + 1)})
                else:
                    da_sub = da
        else:
            da_sub = da
        da_plot = da_sub.mean(dim='time') if 'time' in da_sub.dims else da_sub
        plt.figure(figsize=(8, 6))
        da_plot.plot(cmap='viridis')
        plt.title(f'UK subset mean: {varname}')
        plt.show()
    finally:
        try:
            ds.close()
        except Exception:
            pass



# helper: apply slice selection robustly even if coords are descending
def _apply_sel(ds, sel_map):
    """Apply selection mapping to an xarray Dataset.

    This helper supports both 1D coordinate slicing via ds.sel and
    a fallback for datasets where latitude/longitude are 2D arrays
    by computing a boolean mask and cropping the dataset with
    .isel on the corresponding index ranges.
    """
    if not sel_map:
        return ds

    # If both a latitude and longitude slice are requested and the
    # dataset exposes 2D lat/lon coordinate arrays, perform a mask-based
    # crop to the bounding box to avoid sel() failures on 2D coords.
    lat_candidates = ('latitude', 'lat', 'y')
    lon_candidates = ('longitude', 'lon', 'x')
    # Find any matching lat/lon keys in the provided sel_map that are
    # actually present in the dataset coords
    lat_name = next((k for k in sel_map.keys() if k in ds.coords and k.lower() in lat_candidates), None)
    lon_name = next((k for k in sel_map.keys() if k in ds.coords and k.lower() in lon_candidates), None)

    if lat_name and lon_name and isinstance(sel_map.get(lat_name), slice) and isinstance(sel_map.get(lon_name), slice):
        try:
            lat_da = ds.coords[lat_name]
            lon_da = ds.coords[lon_name]
            lat_vals = getattr(lat_da, 'values', None)
            lon_vals = getattr(lon_da, 'values', None)
            # If either coordinate is 2D (or higher), use mask cropping
            if (hasattr(lat_vals, 'ndim') and lat_vals.ndim > 1) or (hasattr(lon_vals, 'ndim') and lon_vals.ndim > 1):
                # Build boolean mask for points inside the bbox
                lat0, lat1 = float(sel_map[lat_name].start), float(sel_map[lat_name].stop)
                lon0, lon1 = float(sel_map[lon_name].start), float(sel_map[lon_name].stop)
                mask = ((lat_da >= lat0) & (lat_da <= lat1) & (lon_da >= lon0) & (lon_da <= lon1))

                # mask dims are typically (y, x) or similar; reduce to index ranges
                mask_dims = mask.dims
                if len(mask_dims) >= 2 and np is not None:
                    d0, d1 = mask_dims[0], mask_dims[1]
                    rows = mask.any(dim=d1)
                    cols = mask.any(dim=d0)
                    try:
                        r_idx = np.where(rows.values)[0]
                        c_idx = np.where(cols.values)[0]
                    except Exception:
                        r_idx = np.asarray([], dtype=int)
                        c_idx = np.asarray([], dtype=int)

                    # If no overlap, return dataset unchanged (caller can handle empty result)
                    if r_idx.size == 0 or c_idx.size == 0:
                        return ds

                    r_slice = slice(int(r_idx.min()), int(r_idx.max()) + 1)
                    c_slice = slice(int(c_idx.min()), int(c_idx.max()) + 1)

                    ds = ds.isel({d0: r_slice, d1: c_slice})
                    # Remove handled lat/lon entries so they aren't applied again below
                    sel_map = dict(sel_map)
                    sel_map.pop(lat_name, None)
                    sel_map.pop(lon_name, None)
        except Exception:
            # Fall back to per-dim sel below if anything goes wrong
            pass

    # Apply any remaining selections using ds.sel, with ordering handling
    for coord, val in list(sel_map.items()):
        # Only attempt selection if dataset has the coord
        if coord not in ds.coords and coord not in ds.dims:
            continue
        # if the selector is a slice object, handle coordinate ordering
        if isinstance(val, slice):
            start, stop = val.start, val.stop
            try:
                coords = ds[coord]
            except Exception:
                coords = ds.coords.get(coord)
            # if coords missing or empty, skip
            if coords is None or getattr(coords, 'size', 0) == 0:
                continue
            try:
                first = float(coords.values.flat[0])
                last = float(coords.values.flat[-1])
            except Exception:
                # fallback to default sel
                ds = ds.sel({coord: slice(start, stop)})
                continue
            if first <= last:
                ds = ds.sel({coord: slice(start, stop)})
            else:
                ds = ds.sel({coord: slice(stop, start)})
        else:
            # scalar selection
            ds = ds.sel({coord: val})
    return ds


def _identity(paths, **kwargs):
    # ensure we always return a list of strings
    if isinstance(paths, (str, bytes)):
        return [paths]
    return list(paths)


class DatasetLoader:
    OPENDAP_BASE_URL = "https://dap.ceda.ac.uk/thredds/dodsC"
    _basedir = "."
    _template = "file_{number:02d}"
    _comps = {"number": range(1, 11)}
    _mode = "local"

    def __init__(self, basedir=None, template=None, comps=None, name="dataset", 
                 loader=None, mode="local"):
        """Initialize a lightweight dataset loader helper."""
        self.basedir = basedir or self._basedir
        self.dsname = name
        self.template = template or self._template
        # allow overriding available components per-instance
        self.comps = comps if comps is not None else self._comps
        self._stack = None
        # set up loader - either a string naming a package, a callable, or an object
        self._last_sel = None  # will hold selection kwargs for loader (e.g., sel for xarray)

        self.mode = "local" if mode in ("local", "ceda") else "remote"
        if self.mode == "remote":
            # Ensure we have a CEDA access token set in the environment
            if "CEDA_TOKEN" not in os.environ:
                username = os.environ.get("CEDA_USERNAME", "") or input("Tell me your CEDA username:")
                token = get_ceda_access_token(username)
                os.environ["CEDA_TOKEN"] = token
            else:
                token = os.environ["CEDA_TOKEN"]

            self.sess = requests.Session()
            self.sess.headers.update({"Authorization": f"Bearer {token}"})

        else:
            self.sess = None

        self._setup_loader(loader)

    def _setup_loader(self, loader):
        """Resolve the provided `loader` into a callable that accepts an iterable/list of file paths and returns a loaded dataset/object."""
        print("Setting up loader:", loader)
        loader = "cf" if loader == "cfpython" else loader

        # If loader is None, provide an identity loader that returns the list of paths
        if loader is None:
            self.loader = _identity
            return

        # If the user provided a callable, use it directly
        if callable(loader):
            self.loader = loader
            return

        # If loader is a string, attempt to import module and create a wrapper
        if isinstance(loader, str):
            try:
                module = __import__(loader, fromlist=['*'])
            except Exception as exc:
                raise ImportError(f"Could not import loader module '{loader}': {exc}") from exc

            # Prefer common xarray multi-file opener if available
            if loader == "xarray":
                def _open(paths, **kwargs):
                    # Extract selection kwargs (e.g. 'sel') and apply after opening the combined dataset if present
                    sel = kwargs.pop('sel', None) or kwargs.pop('subset', None)
                    # Accept single path or iterable of paths
                    if isinstance(paths, (str, bytes)):
                        paths_iter = [paths]
                    else:
                        paths_iter = list(paths)

                    if len(paths_iter) > 1 and self.mode == "remote": 
                        raise Exception("When connecting to remote OPENDAP, multiple files cannot be opened"
                                        " together due to server limitations. Please select a single file at a time.")

                    if self.mode == "remote":
                        # For remote mode, convert local paths to OPENDAP URLs
                        paths_iter = [f"{self.OPENDAP_BASE_URL}{fpath}" for fpath in paths_iter]
                        # Note: xarray will use the CEDA_TOKEN from the environment for authentication
                        kwargs.update({"session": self.sess, "engine": "pydap"})
                        ds = module.open_dataset(paths_iter[0], **kwargs)

                    else:
                        ds = module.open_mfdataset(paths_iter, **kwargs)

                    if sel:
                        try:
                            ds_sel = _apply_sel(ds, sel)
                            return ds_sel
                        except Exception:
                            # If selection fails, return dataset unchanged
                            return ds
                    return ds

                self.loader = _open
                return

            # Support cf-python (cf) library: if module exposes `read` and looks like cf, wrap it
            # so DatasetLoader(loader='cfpython') returns cf.FieldList / cf.Field objects from files.
            # The wrapper attempts to apply selection via cf.read where possible; if cf.read doesn't
            # accept selection kwargs, it falls back to the tempfile approach using xarray to subset
            # and then reading that subset with cf.read.
            elif loader == 'cf':
                def _open_cf(paths, **kwargs):
                    sel = kwargs.pop('sel', None) or kwargs.pop('subset', None)
                    # Accept single path or iterable of paths
                    if isinstance(paths, (str, bytes)):
                        paths_iter = [paths]
                    else:
                        paths_iter = list(paths)

                    # If no selection requested, try direct cf.read
                    if not sel:
                        try:
                            return module.read(paths_iter)
                        except Exception:
                            return module.read(paths_iter[0])

                    # If selection requested, first try passing selection directly to cf.read
                    # via a few common signatures. This keeps loading/selection within cf-python
                    # when supported.
                    tried = []
                    try_signatures = [
                        lambda: module.read(paths_iter, **sel),
                        lambda: module.read(paths_iter, constraints=sel),
                        lambda: module.read(paths_iter, select=sel),
                        lambda: module.read(paths_iter, subset=sel),
                    ]
                    for fn in try_signatures:
                        try:
                            res = fn()
                            return res
                        except Exception as exc:
                            tried.append(str(type(exc).__name__))
                            continue

                self.loader = _open_cf
                return

        raise ValueError('loader must be a callable, None, or the name of an importable module')

    def load(self, *, check_exists=False, **sels):
        """Return loaded dataset (or list of paths) based on selectors.

        Parameters:
        - check_exists (bool): if True, assert that all generated file paths exist on disk.
        - **sels: selectors passed to _select (e.g., var_id=[...], time_range=[start,end])
        """
        files = self._select(**sels)

        if check_exists:
            missing = [p for p in files if not os.path.exists(p)]
            if missing:
                raise AssertionError(f"Missing files: {missing[:10]}... (showing up to 10)")

        # If _select set a selection mapping (e.g. lat/lon -> real coord names), pass it to the loader
        sel = getattr(self, '_last_sel', None)
        if sel:
            return self.loader(files, sel=sel)

        return self.loader(files)

    def existing_paths(self, **sels):
        """Return only the generated file paths that exist on disk for the given selectors.

        This is a convenience helper that calls _select(**sels) and filters by os.path.exists.
        """
        files = self._select(**sels)
        return [p for p in files if os.path.exists(p)]

    def _select(self, **sels):
        """Apply selections to `self.comps` and produce a list (or iterable) of file paths.

        Returns a list of file paths with `self.template` formatted and joined with `self.basedir`."""
        # Normalize selectors: accept plural forms by stripping trailing 's' if needed
        selectors = {}
        for key, val in sels.items():
            if key in self.comps:
                selectors[key] = val
                continue
            # try plural/singular handling: 'years' -> 'year'
            if key.endswith('s') and key[:-1] in self.comps:
                selectors[key[:-1]] = val
                continue
            # try adding 's' to match comps (e.g., 'month' -> 'months'), prefer exact match first
            if (key + 's') in self.comps:
                selectors[key + 's'] = val
                continue
            # otherwise keep as-is (may raise later)
            selectors[key] = val

        # For each component, determine the set of values to iterate over
        comp_iters = {}
        for comp, choices in self.comps.items():
            if comp in selectors and selectors[comp] is not None:
                sel = selectors[comp]
                # If the selector is a single scalar, make it iterable
                if isinstance(sel, (str, bytes)) or not hasattr(sel, '__iter__'):
                    comp_iters[comp] = list([sel])
                else:
                    comp_iters[comp] = list(sel)
            else:
                # use default component choices
                # if it's a range or generator, materialise to list
                if hasattr(choices, '__iter__') and not isinstance(choices, (str, bytes, dict)):
                    comp_iters[comp] = list(choices)
                else:
                    comp_iters[comp] = [choices]

        # --- time-range expansion: if template contains time fields and user supplied a time_range,
        #     expand the range into year/month/day/hour/minute/second component lists (if not already provided)
        formatter = _string.Formatter()
        template_fields = [fname for _, fname, _, _ in formatter.parse(self.template) if fname]

        # Capture per-field format specs and build a base template without format-specifiers.
        field_specs = {}
        parts = []
        for literal, fname, fmt, conv in formatter.parse(self.template):
            if fname:
                field_specs[fname] = fmt or ''
                parts.append(literal + '{' + fname + '}')
            else:
                parts.append(literal)
        base_template = ''.join(parts)

        time_components = [c for c in ('year', 'month', 'day', 'hour', 'minute', 'second') if c in template_fields]

        # look for a time_range selector if user supplied one (accept 'time_range' or 'time')
        time_range = selectors.get('time_range') or selectors.get('time') or selectors.get('timerange')
        if time_components and time_range:
            # Parse time_range: expect [start, end] as ISO-like strings or datetimes
            def _to_dt(x):
                if isinstance(x, datetime):
                    return x
                if isinstance(x, str):
                    try:
                        return datetime.fromisoformat(x)
                    except Exception:
                        # fallback common formats
                        for fmt in ('%Y-%m-%d', '%Y-%m-%dT%H:%M:%S', '%Y-%m-%d %H:%M:%S'):
                            try:
                                return datetime.strptime(x, fmt)
                            except Exception:
                                pass
                        raise
                raise ValueError('time_range entries must be datetime or ISO-like string')

            if not hasattr(time_range, '__iter__'):
                raise ValueError('time_range must be an iterable of two items: start and end')
            tr = list(time_range)
            if len(tr) != 2:
                raise ValueError('time_range must contain exactly two items: start and end')
            start = _to_dt(tr[0])
            end = _to_dt(tr[1])
            if end < start:
                raise ValueError('time_range end must be >= start')

            # determine resolution (smallest unit present in template)
            if 'second' in time_components:
                unit = 'second'
            elif 'minute' in time_components:
                unit = 'minute'
            elif 'hour' in time_components:
                unit = 'hour'
            elif 'day' in time_components:
                unit = 'day'
            elif 'month' in time_components:
                unit = 'month'
            else:
                unit = 'year'

            # generate datetimes between start and end inclusive
            def _month_range(s, e):
                cur = s.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
                out = []
                while cur <= e:
                    out.append(cur)
                    # increment month
                    year = cur.year + (cur.month // 12)
                    month = (cur.month % 12) + 1
                    cur = cur.replace(year=year, month=month)
                return out

            def _year_range(s, e):
                cur = s.replace(month=1, day=1, hour=0, minute=0, second=0, microsecond=0)
                out = []
                while cur <= e:
                    out.append(cur)
                    cur = cur.replace(year=cur.year + 1)
                return out

            dates = []
            if unit == 'second':
                step = timedelta(seconds=1)
                cur = start
                while cur <= end:
                    dates.append(cur)
                    cur += step
            elif unit == 'minute':
                step = timedelta(minutes=1)
                cur = start
                while cur <= end:
                    dates.append(cur)
                    cur += step
            elif unit == 'hour':
                step = timedelta(hours=1)
                cur = start
                while cur <= end:
                    dates.append(cur)
                    cur += step
            elif unit == 'day':
                step = timedelta(days=1)
                cur = start
                while cur <= end:
                    dates.append(cur)
                    cur += step
            elif unit == 'month':
                dates = _month_range(start, end)
            else:
                dates = _year_range(start, end)

            # Build time-based value lists from the expanded dates
            time_vals = {
                'year': sorted({d.year for d in dates}),
                'month': sorted({d.month for d in dates}),
                'day': sorted({d.day for d in dates}),
                'hour': sorted({d.hour for d in dates}),
                'minute': sorted({d.minute for d in dates}),
                'second': sorted({d.second for d in dates}),
            }

            # For each requested time component, restrict (intersect) existing comp choices
            # with the values derived from the time_range. If no existing choices, use the time_vals.
            for tc in ('year', 'month', 'day', 'hour', 'minute', 'second'):
                if tc in time_components:
                    existing = comp_iters.get(tc)
                    if existing:
                        # intersect and keep order
                        comp_iters[tc] = sorted(x for x in existing if x in set(time_vals[tc]))
                    else:
                        comp_iters[tc] = time_vals[tc]

        # Build all combinations of components (cartesian product) in template order
        # Validate that template fields are present in comps
        # (template_fields was computed earlier)
        formatter = _string.Formatter()
        template_fields = [fname for _, fname, _, _ in formatter.parse(self.template) if fname]
        missing = [f for f in template_fields if f not in comp_iters]
        if missing:
            raise ValueError(f"Template references fields not in components: {missing}")

        keys = list(comp_iters.keys())

        # Ensure each comp_iters entry is a flat list of scalar values (recursively flatten nested lists/tuples).
        def _flatten_to_scalars(x):
            out = []
            if isinstance(x, (list, tuple)):
                for el in x:
                    out.extend(_flatten_to_scalars(el))
                return out
            return [x]

        for k in keys:
            comp_iters[k] = _flatten_to_scalars(comp_iters.get(k))

        # Debug: inspect comp_iters to help diagnose nested-list issues
        # try:
        #     _debug_repr = {k: (type(v).__name__, v if (not isinstance(v, list) or len(v) < 10) else v[:10]) for k, v in comp_iters.items()}
        #     print('DEBUG comp_iters:', _debug_repr)
        # except Exception:
        #     pass

        combos = product(*(comp_iters[k] for k in keys))

        paths = []
        for combo in combos:
            values = dict(zip(keys, combo))
            # Coerce any singleton lists/tuples to scalar values to avoid formatting errors
            for kk, vv in list(values.items()):
                if isinstance(vv, (list, tuple)):
                    if len(vv) == 1:
                        values[kk] = vv[0]
                    else:
                        raise ValueError(f"Component '{kk}' resolved to a non-scalar value {vv}; this usually means nested lists in component iterables. Please check selectors and component definitions.")

            # Apply per-field formatting (respecting any format-spec from the original template)
            formatted_values = {}
            for kk, vv in values.items():
                spec = field_specs.get(kk, '')
                # prefer numeric formatting where requested; fall back to str()
                if spec:
                    try:
                        formatted_values[kk] = format(vv, spec)
                    except Exception:
                        formatted_values[kk] = str(vv)
                else:
                    # leave strings as-is, but ensure non-strings are stringified
                    formatted_values[kk] = vv if isinstance(vv, str) else str(vv)

            try:
                fname = base_template.format(**formatted_values)
            except Exception as exc:
                # if formatting fails, raise a helpful error
                raise ValueError(f'Error formatting template "{self.template}" with values {values}: {exc}') from exc
            # join with basedir if provided
            path = os.path.join(self.basedir, fname) if self.basedir else fname
            paths.append(path)

        # Handle optional lat/lon selectors: translate user-provided lat/lon ranges to the actual coordinate
        # variable names used in the files (e.g., 'latitude'/'longitude' or 'lat'/'lon'). We store the
        # resolved selection mapping in self._last_sel so load() can forward it to the loader wrapper.
        self._last_sel = None
        lat_sel = selectors.get('lat') or selectors.get('latitude')
        lon_sel = selectors.get('lon') or selectors.get('longitude')
        if lat_sel is not None or lon_sel is not None:
            # normalize to (min, max) floats
            def _norm_range(v):
                if v is None:
                    return None
                if hasattr(v, '__iter__') and not isinstance(v, (str, bytes)):
                    if len(v) == 2:
                        a, b = float(v[0]), float(v[1])
                        return (min(a, b), max(a, b))
                    raise ValueError('lat/lon selectors must be scalar or two-item iterable')
                return (float(v), float(v))
            lat_rng = _norm_range(lat_sel)
            lon_rng = _norm_range(lon_sel)
            # attempt to discover coordinate names by opening the first existing file (if any)

            sample_path = None
            for p in paths:
                if os.path.exists(p):
                    sample_path = p
                    break
            lat_name = None
            lon_name = None
            if sample_path is not None:
                try:
                    ds_sample = xr.open_dataset(sample_path, decode_coords='all')
                    coords = list(ds_sample.coords.keys())
                    for cand in ('latitude', 'lat', 'y'):
                        if cand in coords:
                            lat_name = cand
                            break
                    for cand in ('longitude', 'lon', 'x'):
                        if cand in coords:
                            lon_name = cand
                            break
                    ds_sample.close()
                except Exception:
                    # if opening fails, fall back to common names
                    lat_name = None
                    lon_name = None
            # fallback defaults if we couldn't discover real names
            if lat_name is None:
                lat_name = 'latitude' if 'latitude' in template_fields or True else 'lat'
            if lon_name is None:
                lon_name = 'longitude' if 'longitude' in template_fields or True else 'lon'
            sel = {}
            if lat_rng is not None:
                sel[lat_name] = slice(lat_rng[0], lat_rng[1])
            if lon_rng is not None:
                sel[lon_name] = slice(lon_rng[0], lon_rng[1])
            self._last_sel = sel

        return paths

    def __iter__ (self):
        return self

    def __next__ (self):
        # Allows the class instance to work as an iterator (often used by ML packages)
        if not self._stack:
            self._stack = self.load()
        try:
            return self._stack.pop()
        except Exception:
            raise StopIteration



def file_md5(fname, block_size=65536):
    """Compute the MD5 checksum of a file."""
    hash_md5 = hashlib.md5()
    with open(fname, "rb") as f:
        for chunk in iter(lambda: f.read(block_size), b""):
            hash_md5.update(chunk)
    return hash_md5.hexdigest()


ERA5_CONF = {
    'basedir': '/badc/ecmwf-era5/data/oper/an_sfc',
    'template': '{year:04d}/{month:02d}/{day:02d}/ecmwf-era5_oper_an_sfc_{year:04d}{month:02d}{day:02d}0000.{var_id}.nc',
    'comps': {
        'var_id': '10u 10v 2d 2t asn cape ci msl sd skt sst tcc tcwv'.split(),
        'year': range(1978, 2026),
    },
    'name': 'era5_an_sfc',
}


def test_loader_paths_era5():
    # Example usage: using default loader (None) — returns the list of paths
    conf = ERA5_CONF.copy()
    conf['loader'] = None
    loader = DatasetLoader(**conf)
    paths = loader.load(var_id=["2t"], time_range=["2020-02-01", "2020-02-05"])  # check_exists defaults to False
    assert len(paths) == 5   # type: ignore

    # If you want to assert files exist, call load with check_exists=True (this will raise AssertionError if missing):
    # paths = loader.load(var_id=["2t"], time_range=["2020-02-01", "2020-02-05"], check_exists=True)
    missing = [p for p in paths if not os.path.exists(p)]              # type: ignore
    print('Generated', len(paths), 'paths, missing:', len(missing))    # type: ignore
    if missing:
        raise FileNotFoundError(f"{len(missing)} files are missing; see output")
    else:
        print('All files exist!')
        print(f"E.g.: {paths[0]}")    # type: ignore


test_loader_paths_era5()


def test_loader_xarray_era5(mode='local', time_range=None):
    # Example usage: using default loader (None) — returns xarray dataset
    conf = ERA5_CONF.copy()
    conf['loader'] = 'xarray'
    conf['mode'] = mode
    loader = DatasetLoader(**conf)

    time_range = time_range or ["2020-02-01", "2020-02-05"]
    ds = loader.load(var_id=["2t"], time_range=time_range)  # check_exists defaults to False
    assert isinstance(ds, xr.Dataset)

    varname = list(ds.data_vars)[0]
    print('Plotting variable:', varname)
    da_t0 = ds[varname].isel(time=slice(0, 1)) if 'time' in ds[varname].dims else ds[varname]
    plt.figure(figsize=(12, 6))
    da_t0.plot(x='longitude', y='latitude', cmap='viridis')
    plt.title(f'{varname} at time=0.')
    plt.xlabel('Longitude')
    plt.ylabel('Latitude')
    plt.tight_layout()
    # Save the figure to a file
    fig_name = 'global-era-temp.png'
    plt.savefig(fig_name)

    plt_md5 = "f57702dc718371d32d8f5e8853780e36"
    assert file_md5(fig_name) == plt_md5, "The output plot image has changed, possibly due to changes in dependencies."


test_loader_xarray_era5(mode='local')

try:
    test_loader_xarray_era5(mode='remote')
except Exception as exc:
    print("[INFO] Failed to load multiple files over OpenDAP (as expected):", exc)


test_loader_xarray_era5(mode='remote', time_range=["2020-02-01", "2020-02-01"])  # single day only


def test_loader_xarray_era5_africa():
    """Example usage: using xarray loader with lat/lon selection for an Africa subset."""
    # New demo: request an Africa spatial subset via lat/lon selectors and plot if available

    # Africa approx bounding box
    africa_lat = [-50, 50]
    africa_lon = [-25, 60]

    conf = ERA5_CONF.copy()
    conf['loader'] = 'xarray'
    loader = DatasetLoader(**conf)
    ds = loader.load(var_id=["2t"], time_range=["2020-02-01", "2020-02-05"], lat=africa_lat, lon=africa_lon)
    assert isinstance(ds, xr.Dataset)

    varname = list(ds.data_vars)[0]
    da = ds[varname]
    da_mean = da.mean(dim='time') if 'time' in da.dims else da
    fig = plt.figure(figsize=(6, 12))
    ax = fig.add_subplot(1, 1, 1)
    print("Plotting Africa subset mean:", varname)
    # xarray will usually use lon/lat or longitude/latitude as coord names; da_mean.plot autodetects them
    da_mean.plot(cmap='viridis', ax=ax)
    ax.set_title(f'Africa subset mean: {varname}')
    # Save the figure to a file
    fig_name = 'africa-era-temp.png'
    plt.savefig(fig_name)

    plt_md5 = "c1e39d76cec023b832600e19bbb3dfb2"
    assert file_md5(fig_name) == plt_md5, "The output plot image has changed, possibly due to changes in dependencies."

test_loader_xarray_era5_africa()


def test_loader_cfpython_era5():
    # Example usage — returns cf.FieldList or cf.Field objects if cf is installed
    conf = ERA5_CONF.copy()
    conf['loader'] = 'cfpython'
    loader = DatasetLoader(**conf)
    fieldlist = loader.load(var_id=["2t"], time_range=["2020-02-01", "2020-02-05"])  # check_exists defaults to False
    assert isinstance(fieldlist, cf.FieldList)
    field = fieldlist[0]
    varname = field.get_property("long_name") or field.get_property("standard_name") or field.get_property("name") or "unknown"
    print('Plotting variable:', varname)
    plt.figure(figsize=(12, 6))
    arr = field.squeeze().data
    norm_arr = (arr - np.nanmin(arr)) / (np.nanmax(arr) - np.nanmin(arr))  # normalize to 0-1
    plt.imshow(norm_arr, interpolation='none', cmap='viridis')

    plt.title(f'{varname} at time=0')
    # Save the figure to a file
    fig_name = 'global-era-temp-cf.png'
    plt.savefig(fig_name)

    plt_md5 = "e0d045dfeba43ec5998b5e8d34ada93e"
    assert file_md5(fig_name) == plt_md5, "The output plot image has changed, possibly due to changes in dependencies."


test_loader_cfpython_era5()


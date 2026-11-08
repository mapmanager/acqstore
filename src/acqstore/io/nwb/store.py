"""Shared local NWB storage for application-owned analysis and schemas."""

from __future__ import annotations

import json
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
from typing import Any, Literal
from collections.abc import Iterator

import numpy as np
import pandas as pd

from acqstore.io.nwb.recordings import ElectrodeMetadata, RecordingData


class NwbStore:
    """Read and write named application content in standard NWB scratch objects.

    JSON and tables have separate namespaces. Each item has a companion JSON
    Schema, supplied by its application. Schemas are stored without interpreting
    or validating their contents. Tables preserve named columns and values;
    pandas indexes are not part of the table contract.

    Creation mode builds content in memory and writes once on successful context
    exit or explicit close. Append mode writes custom-content updates immediately;
    replacement is not transactional. Raw acquisition additions require creation
    mode. Callers must ensure exclusive access during writes.

    Args:
        path: Local HDF5 file or Zarr directory.
        mode: ``w`` creates a new file, ``r`` reads, and ``a`` updates an existing
            file. Creation refuses to overwrite an existing path.
        backend: Storage format, inferred from a ``.zarr`` suffix if omitted.
        metadata: NWBFile constructor values, required only when creating a file.
            Must include identifier, session_description, and an aware
            session_start_time. No session values are inferred.

    Raises:
        ValueError: Mode, backend, or creation metadata is invalid.
        FileExistsError: Creation targets an existing path.
        FileNotFoundError: Reading or updating targets a missing path.
        ImportError: The requested optional backend is not installed.
    """

    def __init__(
        self,
        path: str | Path,
        mode: Literal['r', 'w', 'a'] = 'r',
        *,
        backend: Literal['hdf5', 'zarr'] | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Open or create a logical store without retaining backend handles.

        Args:
            path: Local NWB file or Zarr directory.
            mode: Creation, read, or existing-file update mode.
            backend: Explicit backend or suffix-based selection when omitted.
            metadata: NWBFile constructor values for creation only.

        Raises:
            ValueError: Mode, backend, or metadata is invalid.
            FileExistsError: Creation would overwrite a path.
            FileNotFoundError: An existing-file operation targets a missing path.
            ImportError: The selected optional backend is unavailable.
        """
        self.path = Path(path)
        self.mode = mode
        self.backend = ('zarr' if self.path.suffix == '.zarr' else 'hdf5') if backend is None else backend
        self._closed = False
        self._pending = None
        if mode not in {'r', 'w', 'a'} or self.backend not in {'hdf5', 'zarr'}:
            raise ValueError('Expected mode r/w/a and backend hdf5/zarr')
        if mode == 'w':
            if self.path.exists():
                raise FileExistsError(self.path)
            values = dict(metadata or {})
            stamp = values.get('session_start_time')
            if not values.get('identifier') or not values.get('session_description'):
                raise ValueError('Creation requires identifier and session_description')
            if not isinstance(stamp, datetime) or stamp.utcoffset() is None:
                raise ValueError('Creation requires timezone-aware session_start_time')
            from pynwb import NWBFile

            self._pending = NWBFile(**values)
        else:
            if metadata is not None:
                raise ValueError('metadata is accepted only in mode w')
            if not self.path.exists():
                raise FileNotFoundError(self.path)
            with self._io('r') as io:
                io.read()

    def _io(self, mode: str) -> Any:
        """Construct a backend I/O handle.

        Args:
            mode: Backend open mode.

        Returns:
            A context-managed NWB I/O handle.
        """
        if self.backend == 'hdf5':
            from pynwb import NWBHDF5IO

            return NWBHDF5IO(str(self.path), mode=mode)
        from hdmf_zarr import NWBZarrIO

        return NWBZarrIO(str(self.path), mode=mode)

    @contextmanager
    def _session(self, *, write: bool = False) -> Iterator[Any]:
        """Access the creation model or a short-lived existing-file handle.

        Args:
            write: Whether the operation changes stored content.

        Yields:
            The in-memory or backend-loaded NWBFile.
        """
        self._check(write=write)
        if self._pending is not None:
            yield self._pending
        else:
            with self._io('a' if write else 'r') as io:
                nwb = io.read()
                yield nwb
                if write:
                    io.write(nwb)

    def _check(self, *, write: bool = False) -> None:
        """Check the store lifecycle and access mode.

        Args:
            write: Whether write permission is required.

        Raises:
            ValueError: The store is closed.
            PermissionError: The store is read-only.
        """
        if self._closed:
            raise ValueError('Store is closed')
        if write and self.mode == 'r':
            raise PermissionError('Store is read-only')

    @staticmethod
    def _key(kind: str, name: str) -> str:
        """Encode an application name as a safe scratch object name.

        Args:
            kind: Content namespace.
            name: Nonempty application name, including string enum values.

        Returns:
            A reversible scratch object name.

        Raises:
            ValueError: The application name is empty or not a string.
        """
        if not isinstance(name, str) or not name:
            raise ValueError('Content names must be nonempty strings')
        return f'acqstore_{kind}_{name.encode("utf-8").hex()}'

    def _replace(self, objects: dict[str, Any]) -> None:
        """Replace only the specified scratch objects using the selected backend.

        Args:
            objects: Scratch names mapped to strings or DynamicTable objects.
        """
        self._check(write=True)
        if self._pending is not None:
            for name, value in objects.items():
                if name in self._pending.scratch:
                    self._pending.scratch.pop(name)
                if isinstance(value, str):
                    self._pending.add_scratch(value, name=name, description='Application-owned content or companion JSON Schema')
                else:
                    self._pending.add_scratch(value)
            return
        if self.backend == 'hdf5':
            import h5py

            with h5py.File(self.path, 'r+') as root:
                for name in objects:
                    if f'scratch/{name}' in root:
                        del root[f'scratch/{name}']
        else:
            import zarr

            root = zarr.open_group(str(self.path), mode='a', use_consolidated=False)
            for name in objects:
                if f'scratch/{name}' in root:
                    del root[f'scratch/{name}']
            # Refresh the index before NWBZarrIO loads cached namespaces.
            zarr.consolidate_metadata(str(self.path))
        with self._io('a') as io:
            nwb = io.read()
            for name, value in objects.items():
                if isinstance(value, str):
                    nwb.add_scratch(value, name=name, description='Application-owned content or companion JSON Schema')
                else:
                    nwb.add_scratch(value)
            io.write(nwb)

    def set_json(self, name: str, data: Any, *, schema: dict[str, Any]) -> None:
        """Create or replace JSON data and its companion schema.

        Args:
            name: Application-owned name.
            data: Strict JSON-compatible value; NaN and infinity are rejected.
            schema: Companion JSON Schema dictionary.

        Raises:
            TypeError: Data or schema cannot be represented as JSON.
            ValueError: A name or numeric value is invalid.
            PermissionError: The store is read-only.
        """
        values = self._schema(name, 'json', schema)
        values[self._key('json', name)] = json.dumps(data, allow_nan=False)
        self._replace(values)

    def _schema(self, name: str, kind: str, schema: dict[str, Any]) -> dict[str, Any]:
        """Serialize a companion schema before any file mutation.

        Args:
            name: Application-owned content name.
            kind: Content namespace.
            schema: JSON Schema dictionary.

        Returns:
            Scratch name and serialized schema mapping.

        Raises:
            TypeError: The schema is not a dictionary or is not serializable.
        """
        if not isinstance(schema, dict):
            raise TypeError('schema must be a JSON Schema dictionary')
        return {self._key(f'{kind}_schema', name): json.dumps(schema, allow_nan=False)}

    def set_table(self, name: str, data: pd.DataFrame, *, schema: dict[str, Any]) -> None:
        """Create or replace a standard NWB DynamicTable and its schema.

        Args:
            name: Application-owned table name.
            data: DataFrame with unique nonempty string column names. The
                reserved NWB column name ``id`` is rejected. Index is discarded.
                Supports NumPy numeric/boolean dtypes and nonmissing strings;
                nullable, nested, and datetime columns are rejected explicitly.
            schema: Companion JSON Schema describing the table.

        Raises:
            TypeError: Data is not a DataFrame or the schema is not serializable.
            ValueError: Column names or values are unsupported.
            PermissionError: The store is read-only.
        """
        from hdmf.common import DynamicTable, VectorData

        if not isinstance(data, pd.DataFrame):
            raise TypeError('data must be a pandas DataFrame')
        values = self._schema(name, 'table', schema)
        if not data.columns.is_unique or not len(data.columns) or any(not isinstance(c, str) or not c or c == 'id' for c in data.columns):
            raise ValueError('Tables require unique nonempty string columns excluding id')
        key = self._key('table', name)
        columns = []
        for column in data.columns:
            series = data[column]
            if series.dtype.kind in 'biuf' and not isinstance(series.dtype, pd.api.extensions.ExtensionDtype):
                array = series.to_numpy(copy=True)
            elif all(isinstance(value, str) for value in series) and (len(series) or pd.api.types.is_string_dtype(series.dtype)):
                array = np.asarray(series.tolist(), dtype=str)
            else:
                raise ValueError(f'Column {column!r} requires numeric, boolean, or nonmissing string values')
            columns.append(VectorData(name=column, description=column, data=array))
        values[self._key('table_columns', name)] = json.dumps(list(data.columns))
        values[key] = DynamicTable(
            name=key,
            description='Application-owned analysis table',
            id=np.arange(len(data), dtype=np.int64),
            columns=columns,
            colnames=list(data.columns),
        )
        self._replace(values)

    def _get(self, kind: str, name: str) -> Any:
        """Read and materialize one scratch object.

        Args:
            kind: Content namespace.
            name: Application-owned name.

        Returns:
            A DataFrame for tables or a decoded JSON value otherwise.

        Raises:
            KeyError: The requested object does not exist.
        """
        self._check()
        with self._session() as nwb:
            scratch = nwb.scratch
            item = scratch[self._key(kind, name)]
            if kind == 'table':
                # HDMF omits colnames for empty tables; keep an explicit order.
                order = scratch[self._key('table_columns', name)].data
                if not isinstance(order, (str, bytes)):
                    order = order[()]
                return item.to_dataframe().reindex(columns=json.loads(order)).reset_index(drop=True)
            value = item.data
            if not isinstance(value, (str, bytes)):
                value = value[()]
            return json.loads(value)

    def get_json(self, name: str) -> Any:
        """Read JSON data.

        Args:
            name: Application-owned name.

        Returns:
            The decoded JSON value.

        Raises:
            KeyError: The name is absent.
        """
        return self._get('json', name)

    def get_table(self, name: str) -> pd.DataFrame:
        """Read a table without loading raw acquisition arrays.

        Args:
            name: Application-owned name.

        Returns:
            A materialized DataFrame with a default index.

        Raises:
            KeyError: The name is absent.
        """
        return self._get('table', name)

    def get_schema(self, name: str, *, kind: Literal['json', 'table']) -> dict[str, Any]:
        """Read a content item's companion schema.

        Args:
            name: Application-owned name.
            kind: JSON or table namespace.

        Returns:
            The stored schema dictionary.

        Raises:
            ValueError: The namespace is invalid.
            KeyError: The schema is absent.
        """
        if kind not in {'json', 'table'}:
            raise ValueError('kind must be json or table')
        return self._get(f'{kind}_schema', name)

    def list_names(self, *, kind: Literal['json', 'table']) -> list[str]:
        """List application content names in one namespace.

        Args:
            kind: JSON or table namespace.

        Returns:
            Sorted application names, excluding companion schemas.

        Raises:
            ValueError: The namespace is invalid.
        """
        self._check()
        if kind not in {'json', 'table'}:
            raise ValueError('kind must be json or table')
        prefix = f'acqstore_{kind}_'
        with self._session() as nwb:
            return sorted(
                bytes.fromhex(k[len(prefix) :]).decode()
                for k in nwb.scratch
                if k.startswith(prefix) and not k.startswith((f'{prefix}schema_', f'{prefix}columns_'))
            )

    def add_recording(
        self,
        name: str,
        *,
        mode: Literal['current_clamp', 'voltage_clamp'],
        response: np.ndarray,
        stimulus: np.ndarray | None,
        rate_hz: float,
        starting_time: float,
        electrode: ElectrodeMetadata,
    ) -> None:
        """Add a regularly sampled intracellular recording in SI units.

        Args:
            name: Unique response series name.
            mode: Current-clamp or voltage-clamp mode.
            response: Voltage in volts or clamp current in amperes.
            stimulus: Command current in amperes or voltage in volts; None when
                genuinely absent. Commands are never synthesized.
            rate_hz: Positive finite sample rate in hertz.
            starting_time: Session-relative first sample time in seconds.
            electrode: Explicit device and electrode metadata.

        Raises:
            PermissionError: The store is read-only.
            ValueError: The name, samples, timing, or electrode is invalid.
        """
        from acqstore.io.nwb.recordings import add_recording

        self._check(write=True)
        if self.mode != 'w':
            raise ValueError('Raw recordings must be added during creation, not analysis-update mode')
        with self._session(write=True) as nwb:
            add_recording(
                nwb,
                name=name,
                mode=mode,
                response=response,
                stimulus=stimulus,
                rate_hz=rate_hz,
                starting_time=starting_time,
                electrode=electrode,
            )

    def list_recordings(self) -> list[str]:
        """List intracellular responses without loading their samples.

        Returns:
            Sorted NWB response acquisition names.
        """
        from acqstore.io.nwb.recordings import list_recordings

        self._check()
        with self._session() as nwb:
            return list_recordings(nwb)

    def get_recording(self, name: str, *, start: int = 0, stop: int | None = None) -> RecordingData:
        """Read only the requested regularly sampled response and command range.

        Args:
            name: Response series name.
            start: Inclusive sample index.
            stop: Exclusive sample index or None for the end.

        Returns:
            Materialized SI-unit samples and timing in seconds.

        Raises:
            KeyError: The named response is absent.
            ValueError: Timing, pairing, or sample bounds are unsupported.
        """
        from acqstore.io.nwb.recordings import read_recording

        self._check()
        with self._session() as nwb:
            return read_recording(nwb, name, start=start, stop=stop)

    def add_image(self, name: str, data: np.ndarray, *, axes: Literal['YX', 'CYX']) -> None:
        """Add static grayscale image channels using standard NWB image types.

        Args:
            name: Unique acquisition name.
            data: Numeric image pixels in explicit YX or CYX order.
            axes: Input axes; unsupported volumes or time axes are rejected.

        Raises:
            PermissionError: The store is read-only.
            ValueError: The name, axes, shape, or dtype is unsupported.
        """
        from acqstore.io.nwb.images import add_image

        self._check(write=True)
        if self.mode != 'w':
            raise ValueError('Raw images must be added during creation, not analysis-update mode')
        with self._session(write=True) as nwb:
            add_image(nwb, name=name, data=data, axes=axes)

    def list_images(self) -> list[str]:
        """List standard static image acquisitions without loading pixels.

        Returns:
            Sorted Images acquisition names.
        """
        from acqstore.io.nwb.images import list_images

        self._check()
        with self._session() as nwb:
            return list_images(nwb)

    def get_image(self, name: str) -> np.ndarray:
        """Read static image pixels written by the shared API.

        Args:
            name: Image acquisition name.

        Returns:
            Materialized YX or CYX pixels with the original dtype.

        Raises:
            KeyError: The acquisition is absent.
            ValueError: The image lacks the shared axis declaration.
        """
        from acqstore.io.nwb.images import read_image

        self._check()
        with self._session() as nwb:
            return read_image(nwb, name)

    def close(self) -> None:
        """Write pending creation content and close the logical store.

        Raises:
            FileExistsError: Another writer created the destination meanwhile.
        """
        if self._closed:
            return
        if self._pending is not None:
            if self.path.exists():
                raise FileExistsError(self.path)
            with self._io('w') as io:
                io.write(self._pending)
            self._pending = None
        self._closed = True

    def __enter__(self) -> NwbStore:
        """Enter the store context.

        Returns:
            This open store.
        """
        self._check()
        return self

    def __exit__(self, exc_type: Any, exc: Any, traceback: Any) -> None:
        """Close the store when leaving its context.

        Args:
            exc_type: Exception type, if raised.
            exc: Exception instance, if raised.
            traceback: Exception traceback, if raised.
        """
        if exc_type is not None:
            self._pending = None
            self._closed = True
        else:
            self.close()

import pickle
from copy import deepcopy
from numbers import Number
from typing import Any, Union, no_type_check

import h5py
import numpy as np
import torch
from numpy.typing import ArrayLike

from tianshou.data.batch import Batch, _assert_type_keys, _parse_value


def _to_numpy_batch(x: Batch | dict[Any, Any]) -> Batch:
    """Convert all torch.Tensor leaves in a Batch or dict without redundant deepcopy."""
    is_batch = isinstance(x, Batch)
    result: Batch = x.__class__() if isinstance(x, Batch) else Batch()
    target = result.__dict__
    if not is_batch:
        _assert_type_keys(x.keys())
    for k, v in (x.__dict__ if is_batch else x).items():
        if isinstance(v, torch.Tensor):
            target[k] = v.detach().cpu().numpy()
        elif isinstance(v, Batch | dict):
            target[k] = _to_numpy_batch(v)
        elif is_batch:
            target[k] = v
        else:
            target[k] = _parse_value(v)
    return result


# TODO: confusing name, could actually return a batch...
#  Overrides and generic types should be added
# todo check for ActBatchProtocol
@no_type_check
def to_numpy(x: Any) -> Batch | np.ndarray:
    """Return an object without torch.Tensor."""
    if isinstance(x, torch.Tensor):  # most often case
        return x.detach().cpu().numpy()
    if isinstance(x, np.ndarray):  # second often case
        return x
    if isinstance(x, Batch | dict):
        return _to_numpy_batch(x)
    if isinstance(x, np.number | np.bool_ | Number):
        return np.asanyarray(x)
    if x is None:
        return np.array(None, dtype=object)
    if isinstance(x, list | tuple):
        return to_numpy(_parse_value(x))
    # fallback
    return np.asanyarray(x)


def _to_numba_array(x: ArrayLike | torch.Tensor) -> np.ndarray:
    """Promote half precision for Numba's CPU kernels, preserving other array dtypes."""
    array = to_numpy(x) if isinstance(x, torch.Tensor) else np.asarray(x)
    return array.astype(np.float32) if array.dtype.type is np.float16 else array


def _to_numba_scalar(x: float | np.float16) -> float | np.float32:
    return np.float32(x) if isinstance(x, np.float16) else x


@no_type_check
def to_torch(
    x: Any,
    dtype: torch.dtype | None = None,
    device: str | int | torch.device = "cpu",
) -> Batch | torch.Tensor:
    """Return an object without np.ndarray."""
    if isinstance(x, np.ndarray) and issubclass(
        x.dtype.type,
        np.bool_ | np.number,
    ):  # most often case
        x = torch.from_numpy(x)
        if dtype is not None:
            x = x.type(dtype)
        return x.to(device)
    if isinstance(x, torch.Tensor):  # second often case
        if dtype is not None:
            x = x.type(dtype)
        return x.to(device)
    if isinstance(x, np.number | np.bool_ | Number):
        return to_torch(np.asanyarray(x), dtype, device)
    if isinstance(x, dict | Batch):
        x = Batch(x, copy=True) if isinstance(x, dict) else deepcopy(x)
        x.to_torch_(dtype, device)
        return x
    if isinstance(x, list | tuple):
        return to_torch(_parse_value(x), dtype, device)
    # fallback
    raise TypeError(f"object {x} cannot be converted to torch.")


@no_type_check
def to_torch_as(x: Any, y: torch.Tensor) -> Batch | torch.Tensor:
    """Return an object without np.ndarray.

    Same as ``to_torch(x, dtype=y.dtype, device=y.device)``.
    """
    assert isinstance(y, torch.Tensor)
    return to_torch(x, dtype=y.dtype, device=y.device)


# Note: object is used as a proxy for objects that can be pickled
# Note: mypy does not support cyclic definition currently
Hdf5ConvertibleValues = Union[
    int,
    float,
    Batch,
    np.ndarray,
    torch.Tensor,
    object,
    "Hdf5ConvertibleType",
]

Hdf5ConvertibleType = dict[str, Hdf5ConvertibleValues]


def _to_hdf5_via_pickle(
    x: object,
    y: h5py.Group,
    key: str,
    compression: str | None = None,
) -> h5py.Dataset:
    """Pickle, convert to numpy array and write to HDF5 dataset."""
    data = np.frombuffer(pickle.dumps(x), dtype=np.byte)
    return y.create_dataset(key, data=data, compression=compression)


def to_hdf5(x: Hdf5ConvertibleType, y: h5py.Group, compression: str | None = None) -> None:
    """Copy object into HDF5 group."""
    for k, v in x.items():
        if isinstance(v, Batch | dict):
            # dicts and batches are both represented by groups
            subgrp = y.create_group(k)
            if isinstance(v, Batch):
                subgrp_data: Any = v if type(v) is Batch else v.__getstate__()
                subgrp.attrs["__data_type__"] = "Batch"
            else:
                subgrp_data = v
            to_hdf5(subgrp_data, subgrp, compression=compression)
        elif isinstance(v, torch.Tensor):
            # PyTorch tensors are written to datasets
            dataset = y.create_dataset(k, data=v.detach().cpu().numpy(), compression=compression)
            dataset.attrs["__data_type__"] = "Tensor"
        elif isinstance(v, np.ndarray):
            try:
                # NumPy arrays are written to datasets
                dataset = y.create_dataset(k, data=v, compression=compression)
                dataset.attrs["__data_type__"] = "ndarray"
            except TypeError:
                # If data type is not supported by HDF5 fall back to pickle.
                # This happens if dtype=object (e.g. due to entries being None)
                # and possibly in other cases like structured arrays.
                try:
                    dataset = _to_hdf5_via_pickle(v, y, k, compression=compression)
                except Exception as exception:
                    raise RuntimeError(
                        f"Attempted to pickle {v.__class__.__name__} due to "
                        "data type not supported by HDF5 and failed.",
                    ) from exception
                dataset.attrs["__data_type__"] = "pickled_ndarray"
        elif isinstance(v, int | float):
            # ints and floats are stored as attributes of groups
            y.attrs[k] = v
        else:  # resort to pickle for any other type of object
            try:
                dataset = _to_hdf5_via_pickle(v, y, k, compression=compression)
            except Exception as exception:
                raise NotImplementedError(
                    f"No conversion to HDF5 for object of type '{type(v)}' "
                    "implemented and fallback to pickle failed.",
                ) from exception
            dataset.attrs["__data_type__"] = v.__class__.__name__


def from_hdf5(x: h5py.Group, device: str | None = None) -> Hdf5ConvertibleValues:
    """Restore object from HDF5 group."""
    if isinstance(x, h5py.Dataset):
        # handle datasets via bulk reads rather than element/row-wise sequence iteration
        data_type = x.attrs["__data_type__"]
        if data_type == "ndarray":
            arr = x[()]
            return np.asarray(arr) if x.ndim == 0 else arr
        if data_type == "Tensor":
            arr = x[()]
            tensor = torch.from_numpy(arr if isinstance(arr, np.ndarray) else np.asarray(arr))
            if device is not None and torch.device(device).type != "cpu":
                return tensor.to(device)
            return tensor
        return pickle.loads(x[()])
    # handle groups representing a dict or a Batch
    y = dict(x.attrs.items())
    data_type = y.pop("__data_type__", None)
    for k, v in x.items():
        y[k] = from_hdf5(v, device)
    if data_type == "Batch":
        batch = Batch()
        bdict = batch.__dict__
        for k, v in y.items():
            if (
                isinstance(v, Batch | torch.Tensor)
                or v is None
                or (isinstance(v, np.ndarray) and issubclass(v.dtype.type, np.bool_ | np.number))
            ):
                bdict[k] = v
            else:
                bdict[k] = _parse_value(v)
        return batch
    return y

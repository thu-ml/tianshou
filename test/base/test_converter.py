import io
import warnings
from typing import Any

import h5py
import numpy as np
import pytest
import torch
from torch.distributions import Categorical

from tianshou.data import Batch, ReplayBuffer, VectorReplayBuffer
from tianshou.data.utils.converter import from_hdf5, to_hdf5, to_numpy


@pytest.mark.parametrize(
    "dtype",
    [
        np.bool_,
        np.uint8,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.float16,
        np.float32,
        np.float64,
    ],
)
@pytest.mark.parametrize("shape", [(), (5,), (0,), (0, 3), (4, 7)])
def test_hdf5_roundtrip_all_dtypes_and_shapes_no_warnings(
    dtype: Any,
    shape: tuple[int, ...],
) -> None:
    rng = np.random.default_rng(123)
    if dtype == np.bool_:
        arr = rng.integers(0, 2, size=shape).astype(dtype)
    elif np.issubdtype(dtype, np.integer):
        arr = rng.integers(0, 10, size=shape).astype(dtype)
    else:
        arr = rng.standard_normal(shape).astype(dtype)
    tensor = torch.from_numpy(arr.copy())

    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        to_hdf5({"nd": arr, "th": tensor}, f)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with h5py.File(io.BytesIO(buf.getvalue()), "r") as f:
            restored = from_hdf5(f, device="cpu")

    assert isinstance(restored, dict)
    assert isinstance(restored["nd"], np.ndarray)
    assert restored["nd"].dtype == arr.dtype
    assert restored["nd"].shape == shape
    np.testing.assert_array_equal(restored["nd"], arr)

    assert isinstance(restored["th"], torch.Tensor)
    assert restored["th"].numpy().dtype == arr.dtype
    assert restored["th"].shape == shape
    np.testing.assert_array_equal(restored["th"].numpy(), arr)


def test_hdf5_tensor_device_and_nested_batch_roundtrip() -> None:
    data: dict[str, Any] = {
        "scalar_int": 7,
        "scalar_float": 1.5,
        "none_val": None,
        "obj_arr": np.array([{"k": 1}, None], dtype=object),
        "str_arr": np.array(["alpha", "beta"]),
        "nested": Batch(
            x=np.arange(6, dtype=np.float32),
            y=Batch(z=torch.arange(4, dtype=torch.float32)),
            empty_child=Batch(),
        ),
    }
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        to_hdf5(data, f, compression="gzip")

    with h5py.File(io.BytesIO(buf.getvalue()), "r") as f:
        restored = from_hdf5(f)

    assert isinstance(restored, dict)
    assert restored["scalar_int"] == 7
    assert restored["scalar_float"] == 1.5
    assert restored["none_val"] is None
    assert isinstance(restored["obj_arr"], np.ndarray)
    assert restored["obj_arr"].dtype == object
    assert list(restored["obj_arr"]) == [{"k": 1}, None]
    nested = restored["nested"]
    assert isinstance(nested, Batch)
    assert isinstance(nested.y, Batch)
    assert isinstance(nested.empty_child, Batch)
    assert len(nested.empty_child.get_keys()) == 0
    assert torch.equal(nested.y.z, torch.arange(4, dtype=torch.float32))
    np.testing.assert_array_equal(nested.x, np.arange(6, dtype=np.float32))

    with h5py.File(io.BytesIO(buf.getvalue()), "r") as f:
        restored_meta = from_hdf5(f, device="meta")
    assert isinstance(restored_meta, dict)
    restored_meta_nested = restored_meta["nested"]
    assert isinstance(restored_meta_nested, Batch)
    assert restored_meta_nested.y.z.device.type == "meta"
    assert restored_meta_nested.y.z.shape == (4,)


def test_hdf5_custom_batch_subclass_getstate() -> None:
    class CustomBatch(Batch):
        def __getstate__(self) -> dict[str, Any]:
            state = super().__getstate__()
            state["extra"] = "from_custom_getstate"
            return state

    payload: dict[str, Any] = {"custom": CustomBatch(a=torch.tensor([1.0, 2.0]))}
    buf = io.BytesIO()
    with h5py.File(buf, "w") as f:
        to_hdf5(payload, f)

    with h5py.File(io.BytesIO(buf.getvalue()), "r") as f:
        restored = from_hdf5(f)

    assert isinstance(restored, dict)
    assert isinstance(restored["custom"], Batch)
    assert restored["custom"].extra == "from_custom_getstate"
    np.testing.assert_array_equal(restored["custom"].a, np.array([1.0, 2.0], dtype=np.float32))


def test_to_numpy_batch_and_dict_equivalence() -> None:
    class SubBatch(Batch):
        pass

    dist = Categorical(probs=torch.tensor([[0.3, 0.7], [0.6, 0.4]]))
    original = SubBatch(
        tensor_2d=torch.randn(4, 3),
        numpy_arr=np.arange(8, dtype=np.float32),
        none_val=None,
        dist=dist,
        nested=Batch(t=torch.tensor([1, 2, 3]), arr=np.array([4.0, 5.0])),
        empty_child=Batch(),
    )

    converted = to_numpy(original)
    assert type(converted) is SubBatch
    assert converted is not original
    assert isinstance(original.tensor_2d, torch.Tensor)
    assert isinstance(original.nested.t, torch.Tensor)
    assert isinstance(converted.tensor_2d, np.ndarray)
    assert isinstance(converted.nested.t, np.ndarray)
    assert converted.none_val is None
    assert converted.dist is dist
    assert type(converted.empty_child) is type(original.empty_child)
    assert isinstance(converted.empty_child, Batch)
    assert len(converted.empty_child.get_keys()) == 0

    nested_empty = SubBatch()
    original.empty_child = nested_empty
    converted2 = to_numpy(original)
    assert isinstance(converted2.empty_child, SubBatch)
    assert len(converted2.empty_child.get_keys()) == 0
    np.testing.assert_array_equal(converted.tensor_2d, original.tensor_2d.numpy())
    np.testing.assert_array_equal(converted.nested.t, original.nested.t.numpy())
    np.testing.assert_array_equal(converted.numpy_arr, original.numpy_arr)

    raw_dict: dict[str, Any] = {
        "a": [1, 2, 3],
        "b": torch.tensor([4.0, 5.0]),
        "c": {"d": torch.tensor(9)},
        "s": np.array(["hello", "world"]),
    }
    dict_converted = to_numpy(raw_dict)
    assert isinstance(dict_converted, Batch)
    assert isinstance(dict_converted.a, np.ndarray)
    assert isinstance(dict_converted.b, np.ndarray)
    assert isinstance(dict_converted.c, Batch)
    assert isinstance(dict_converted.c.d, np.ndarray)
    assert dict_converted.s.dtype == object
    np.testing.assert_array_equal(dict_converted.a, np.array([1, 2, 3]))
    np.testing.assert_array_equal(dict_converted.b, np.array([4.0, 5.0]))
    assert dict_converted.c.d.item() == 9

    with pytest.raises(AssertionError):
        to_numpy({1: [1, 2]})


def test_replay_buffer_save_load_hdf5_roundtrip(tmp_path: Any) -> None:
    buf = VectorReplayBuffer(total_size=12, buffer_num=3)
    for step in range(4):
        batch = Batch(
            obs=np.full((3, 4), step, dtype=np.float32),
            obs_next=np.full((3, 4), step + 1, dtype=np.float32),
            act=np.array([0, 1, 2]),
            rew=np.array([1.0, 2.0, 3.0], dtype=np.float32),
            terminated=np.array([step == 3, step == 3, step == 3]),
            truncated=np.array([False, False, False]),
            info=Batch(ep_step=np.full(3, step, dtype=np.int64)),
        )
        buf.add(batch)

    path = tmp_path / "vecbuf.h5"
    buf.save_hdf5(str(path))
    loaded = VectorReplayBuffer.load_hdf5(str(path))

    assert len(loaded) == len(buf)
    np.testing.assert_array_equal(loaded.obs[: len(buf)], buf.obs[: len(buf)])
    np.testing.assert_array_equal(loaded.info.ep_step[: len(buf)], buf.info.ep_step[: len(buf)])

    single = ReplayBuffer(size=4)
    single.add(
        Batch(
            obs=torch.zeros(4, dtype=torch.float32),
            obs_next=torch.ones(4, dtype=torch.float32),
            act=1,
            rew=0.5,
            terminated=False,
            truncated=False,
        ),
    )
    single_path = tmp_path / "single.h5"
    single.save_hdf5(str(single_path))
    loaded_single = ReplayBuffer.load_hdf5(str(single_path))
    assert len(loaded_single) == 1
    np.testing.assert_array_equal(loaded_single.obs[0], np.zeros(4, dtype=np.float32))

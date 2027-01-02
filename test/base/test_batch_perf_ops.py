import warnings
from typing import Any

import numpy as np
import pytest
import torch
from torch.distributions import Categorical

from tianshou.data import Batch


class _SubBatch(Batch):
    pass


class _CustomIAddBatch(Batch):
    def __iadd__(self, rhs: Any) -> "_CustomIAddBatch":  # type: ignore[misc]
        return _CustomIAddBatch(total=self.total + rhs.delta.sum())


class _CustomIMulBatch(Batch):
    def __imul__(self, value: Any) -> "_CustomIMulBatch":  # type: ignore[misc]
        return _CustomIMulBatch(total=self.total * (value + 1))


class _CustomITrueDivBatch(Batch):
    def __itruediv__(self, value: Any) -> "_CustomITrueDivBatch":  # type: ignore[misc]
        return _CustomITrueDivBatch(total=self.total / (value + 1))


def test_split_no_shuffle_zero_copy_views_and_merge_last() -> None:
    obs = np.arange(10 * 3 * 4, dtype=np.float32).reshape(10, 3, 4)
    feat = torch.arange(10 * 5, dtype=torch.float32).reshape(10, 5)
    batch = Batch(
        obs=obs,
        feat=feat,
        sub=Batch(x=np.arange(10, dtype=np.int64)),
        empty_sub=Batch(),
        opt=None,
        dist=Categorical(logits=torch.zeros(10, 4)),
    )

    chunks = list(batch.split(size=3, shuffle=False, merge_last=False))
    assert [len(c) for c in chunks] == [3, 3, 3, 1]
    for i, chunk in enumerate(chunks):
        start = i * 3
        stop = min(start + 3, 10)
        assert np.array_equal(chunk.obs, obs[start:stop])
        assert np.array_equal(chunk.feat.numpy(), feat[start:stop].numpy())
        assert np.array_equal(chunk.sub.x, np.arange(start, stop, dtype=np.int64))
        assert isinstance(chunk.empty_sub, Batch) and len(chunk.empty_sub.get_keys()) == 0
        assert chunk.opt is None
        assert chunk.dist.logits.shape == (stop - start, 4)
        assert np.shares_memory(chunk.obs, obs)
        assert chunk.feat.data_ptr() == feat[start].data_ptr()

    merged = list(batch.split(size=3, shuffle=False, merge_last=True))
    assert [len(c) for c in merged] == [3, 3, 4]
    assert np.array_equal(merged[-1].obs, obs[6:])

    whole = list(batch.split(size=-1, shuffle=False))
    assert len(whole) == 1
    assert len(whole[0]) == 10
    assert np.array_equal(whole[0].obs, obs)

    oversized = list(batch.split(size=20, shuffle=False))
    assert len(oversized) == 1
    assert len(oversized[0]) == 10


def test_split_shuffle_matches_numpy_permutation() -> None:
    batch = Batch(a=np.arange(15), b=Batch(c=np.arange(15, 30)))
    np.random.seed(1234)
    expected_perm = np.random.permutation(15)
    np.random.seed(1234)
    chunks = list(batch.split(size=4, shuffle=True, merge_last=True))
    assert [len(c) for c in chunks] == [4, 4, 7]
    reconstructed = np.concatenate([c.a for c in chunks])
    assert np.array_equal(reconstructed, expected_perm)
    assert np.array_equal(np.concatenate([c.b.c for c in chunks]), expected_perm + 15)


def test_split_empty_and_zero_length() -> None:
    assert list(Batch().split(size=4, shuffle=False)) == []
    assert list(Batch(a=np.zeros(0)).split(size=4, shuffle=False)) == []
    with pytest.raises(AssertionError):
        list(Batch(a=np.zeros(0)).split(size=-1, shuffle=False))


def test_batch_empty_direct_and_indexed() -> None:
    batch = Batch(
        f32=np.ones((4, 3), dtype=np.float32),
        i64=np.ones((4,), dtype=np.int64),
        flag=np.ones((4,), dtype=bool),
        arr0d=np.array(7.0, dtype=np.float64),
        obj=np.array(["a", "b"], dtype=object),
        tensor=torch.ones((2, 5), dtype=torch.float32),
        opt=None,
        empty_sub=Batch(),
        sub=Batch(x=np.arange(4), t=torch.arange(3)),
    )
    emptied = Batch.empty(batch)
    assert isinstance(emptied, Batch)
    assert emptied is not batch
    assert emptied.f32.dtype == np.float32 and np.all(emptied.f32 == 0)
    assert emptied.i64.dtype == np.int64 and np.all(emptied.i64 == 0)
    assert emptied.flag.dtype == np.bool_ and np.all(~emptied.flag)
    assert emptied.arr0d.shape == () and emptied.arr0d == 0.0
    assert emptied.obj.dtype == object and list(emptied.obj) == [None, None]
    assert emptied.tensor.dtype == torch.float32 and torch.all(emptied.tensor == 0)
    assert emptied.opt is None
    assert isinstance(emptied.empty_sub, Batch) and len(emptied.empty_sub.get_keys()) == 0
    assert np.all(emptied.sub.x == 0) and torch.all(emptied.sub.t == 0)
    # Original must remain untouched
    assert np.all(batch.f32 == 1.0)
    assert torch.all(batch.tensor == 1.0)
    emptied.f32[0, 0] = 99.0
    assert batch.f32[0, 0] == 1.0

    # Indexed Batch.empty keeps non-indexed entries intact
    partial_src = Batch(
        f32=np.ones((4, 3), dtype=np.float32),
        obj=np.array(["a", "b"], dtype=object),
        tensor=torch.ones((4, 5), dtype=torch.float32),
    )
    partial = Batch.empty(partial_src, index=slice(0, 2))
    assert np.all(partial.f32[:2] == 0.0)
    assert np.all(partial.f32[2:] == 1.0)
    assert list(partial.obj) == [None, None]
    assert torch.all(partial.tensor[:2] == 0.0)
    assert torch.all(partial.tensor[2:] == 1.0)

    # Non-numeric/non-object ndarray falls back to copy + zero fill
    structured = Batch()
    structured.__dict__["dt"] = np.array([(1, 2.0), (3, 4.0)], dtype=[("a", "i4"), ("b", "f4")])
    emptied_struct = Batch.empty(structured)
    assert emptied_struct.dt.dtype == structured.dt.dtype
    assert emptied_struct.dt.tolist() == [(0, 0.0), (0, 0.0)]

    # Scalar entries emit warning and zero/None-ify
    scalar_batch = Batch()
    scalar_batch.__dict__["num"] = np.int64(5)
    scalar_batch.__dict__["label"] = "abc"
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        emptied_scalar = Batch.empty(scalar_batch)
    assert len(caught) == 2
    assert emptied_scalar.num == 0
    assert emptied_scalar.label is None


def test_out_of_place_arithmetic_and_subclass_overrides() -> None:
    orig_a = np.array([1.0, 2.0, 3.0], dtype=np.float32)
    orig_t = torch.tensor([4.0, 5.0, 6.0], dtype=torch.float32)
    left = Batch(
        a=orig_a,
        t=orig_t,
        info=Batch(),
        sub=Batch(x=np.array([2.0, 4.0], dtype=np.float32)),
    )
    right = Batch(
        t=torch.tensor([10.0, 20.0, 30.0]),
        a=np.array([0.5, 1.5, 2.5], dtype=np.float32),
        info=Batch(ignored=[1]),
        sub=Batch(x=np.array([1.0, 1.0], dtype=np.float32)),
    )

    added = left + right
    assert np.allclose(added.a, [1.5, 3.5, 5.5])
    assert torch.allclose(added.t, torch.tensor([14.0, 25.0, 36.0]))
    assert isinstance(added.info, Batch) and len(added.info.get_keys()) == 0
    assert np.allclose(added.sub.x, [3.0, 5.0])
    # Originals unchanged
    assert np.array_equal(left.a, orig_a)
    assert torch.equal(left.t, orig_t)

    scaled = left * 3.0  # type: ignore[operator]
    assert np.allclose(scaled.a, orig_a * 3.0)
    assert torch.allclose(scaled.t, orig_t * 3.0)
    assert np.allclose(scaled.sub.x, [6.0, 12.0])
    assert np.array_equal(left.a, orig_a)

    divided = left / 2.0  # type: ignore[operator]
    assert np.allclose(divided.a, orig_a / 2.0)
    assert torch.allclose(divided.t, orig_t / 2.0)
    assert np.allclose(divided.sub.x, [1.0, 2.0])
    assert np.array_equal(left.a, orig_a)

    # Validation errors
    with pytest.raises(ValueError, match="different keys"):
        _ = left + Batch(a=orig_a)
    with pytest.raises(TypeError, match="Only addition"):
        _ = left + [1.0]  # type: ignore[operator]
    with pytest.raises(AssertionError, match="multiplication"):
        _ = left * "bad"
    with pytest.raises(AssertionError, match="division"):
        _ = left / "bad"  # type: ignore[operator]

    # Nested custom overrides are preserved
    res_add = Batch(acc=_CustomIAddBatch(total=[10.0])) + Batch(acc={"delta": [1.0, 2.0]})
    assert res_add.acc.total.tolist() == [13.0]
    res_mul = Batch(mul=_CustomIMulBatch(total=[5.0])) * 2.0  # type: ignore[operator]
    assert res_mul.mul.total.tolist() == [15.0]
    res_div = Batch(div=_CustomITrueDivBatch(total=[12.0])) / 2.0  # type: ignore[operator]
    assert res_div.div.total.tolist() == [4.0]

    # Autograd leaf tensors work out-of-place
    w = torch.tensor([2.0, 3.0], requires_grad=True)
    gb = Batch(w=w)
    out = (gb * 4.0 + Batch(w=torch.tensor([1.0, 2.0]))).w.sum()  # type: ignore[operator]
    assert torch.allclose(out, torch.tensor(23.0))
    assert gb.w.requires_grad


def test_to_numpy_and_apply_values_transform_fast_paths() -> None:
    t_grad = torch.tensor([1.0, 2.0], requires_grad=True)
    batch = _SubBatch(
        t=t_grad,
        arr=np.array([3, 4], dtype=np.int64),
        opt=None,
        sub=_SubBatch(inner=torch.tensor([5.0, 6.0]), empty=Batch()),
    )
    np_batch = batch.to_numpy()
    assert isinstance(np_batch, _SubBatch)
    assert isinstance(np_batch.sub, _SubBatch)
    assert isinstance(np_batch.t, np.ndarray) and np.array_equal(np_batch.t, [1.0, 2.0])
    assert isinstance(np_batch.sub.inner, np.ndarray)
    assert isinstance(batch.t, torch.Tensor)
    assert batch.t.requires_grad

    # In-place to_numpy_ mutates nested Batches without deepcopying them
    sub_id = id(batch.sub)
    batch.to_numpy_()
    assert id(batch.sub) == sub_id
    assert not isinstance(batch.t, torch.Tensor)
    assert isinstance(batch.sub.inner, np.ndarray)  # type: ignore[unreachable]

    # apply_values_transform normalizes returned lists/scalars like _parse_value
    src = Batch(a=np.array([1, 2]), sub=Batch(b=np.array([3, 4])))
    transformed = src.apply_values_transform(lambda x: x.tolist())
    assert isinstance(transformed.a, np.ndarray) and transformed.a.tolist() == [1, 2]
    assert isinstance(transformed.sub.b, np.ndarray) and transformed.sub.b.tolist() == [3, 4]
    assert isinstance(src.a, np.ndarray)


def test_to_list_of_dicts_exact_equivalence() -> None:
    empty = Batch()
    assert empty.to_list_of_dicts() == []
    assert Batch(a=np.zeros(0)).to_list_of_dicts() == []

    logits = torch.tensor([[0.1, 0.9], [0.8, 0.2], [0.3, 0.7]])
    batch = Batch(
        obs=np.arange(12, dtype=np.float32).reshape(3, 4),
        act=torch.tensor([0, 1, 0], dtype=torch.int64),
        opt=None,
        empty_sub=Batch(),
        sub=Batch(x=np.array([10, 20, 30]), extra=np.arange(5)),
        dist=Categorical(logits=logits),
    )
    expected = [entry.to_dict() for entry in batch]
    actual = batch.to_list_of_dicts()
    assert len(actual) == len(expected) == 3
    for exp, act in zip(expected, actual, strict=True):
        assert exp.keys() == act.keys()
        assert np.array_equal(exp["obs"], act["obs"])
        assert torch.equal(exp["act"], act["act"])
        assert exp["opt"] is act["opt"] is None
        assert exp["empty_sub"] == act["empty_sub"] == {}
        assert exp["sub"]["x"] == act["sub"]["x"]
        assert torch.equal(exp["dist"].logits, act["dist"].logits)


def test_batch_equality_fast_path_and_fallbacks() -> None:
    # Fast-path array/tensor/nested equality
    b1 = Batch(
        a=np.array([1.0, 2.0], dtype=np.float32),
        b=torch.tensor([3, 4], dtype=torch.int64),
        c=None,
        sub=Batch(x=np.array(5)),
        empty=Batch(),
    )
    b2 = Batch(
        sub=Batch(x=np.array([5])),
        empty=Batch(),
        b=torch.tensor([3, 4], dtype=torch.int64),
        a=np.array([1.0, 2.0], dtype=np.float32),
        c=None,
    )
    assert b1 == b2
    assert b1 == b1

    # Mixed tensor / ndarray with matching dtype vs mismatched dtype
    assert Batch(x=np.array([1.0], dtype=np.float32)) == Batch(
        x=torch.tensor([1.0], dtype=torch.float32),
    )
    assert Batch(x=np.array([1], dtype=np.int64)) == Batch(
        x=torch.tensor([1], dtype=torch.int64),
    )
    assert Batch(x=np.array([1], dtype=np.int64)) != Batch(
        x=torch.tensor([1.0], dtype=torch.float32),
    )
    assert Batch(x=torch.tensor(5)) == Batch(x=torch.tensor([5]))
    assert Batch(x=torch.tensor([5])) != Batch(x=torch.tensor([[5]]))

    # NaN vs NaN is False (matching DeepDiff behavior)
    assert Batch(a=np.array([np.nan])) != Batch(a=np.array([np.nan]))

    # Dtype mismatch is False
    assert Batch(a=np.array([1.0], dtype=np.float32)) != Batch(a=np.array([1.0], dtype=np.float64))

    # Key/value mismatches
    assert b1 != Batch(a=b1.a)
    assert b1 != "not a batch"
    assert b1 != _SubBatch(
        a=b1.a,
        b=b1.b,
        c=None,
        sub=Batch(x=np.array([5])),
        empty=Batch(),
    )

    # Object-array and non-array fallbacks still work identically
    obj1 = Batch(a=np.array(["foo", "bar"], dtype=object), b=np.array([1, 2]))
    obj2 = Batch(a=np.array(["foo", "bar"], dtype=object), b=np.array([1, 2]))
    obj3 = Batch(a=np.array(["foo", "baz"], dtype=object), b=np.array([1, 2]))
    assert obj1 == obj2
    assert obj1 != obj3
    assert Batch(a=np.array([1, 2], dtype=object)) != Batch(a=np.array([1, 3], dtype=object))
    assert Batch(a=None) != Batch(a=np.array([1]))
    assert Batch(a=np.array([1])) != Batch(a=None)

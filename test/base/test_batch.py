import copy
import pickle
from collections.abc import Callable
from itertools import starmap
from typing import Any, cast

import networkx as nx
import numpy as np
import pytest
import torch
from deepdiff import DeepDiff
from torch.distributions import Distribution, Independent, Normal
from torch.distributions.categorical import Categorical

from tianshou.data import Batch, to_numpy, to_torch
from tianshou.data.batch import IndexType, dist_to_atleast_2d, get_sliced_dist


def test_batch() -> None:
    assert list(Batch()) == []
    assert len(Batch().get_keys()) == 0
    assert len(Batch(b={"c": {}}).get_keys()) != 0
    assert len(Batch(b={"c": {}})) == 0
    assert len(Batch(a=Batch(), b=Batch(c=Batch())).get_keys()) != 0
    assert len(Batch(a=Batch(), b=Batch(c=Batch()))) == 0
    assert len(Batch(d=1).get_keys()) != 0
    assert len(Batch(a=np.float64(1.0)).get_keys()) != 0
    assert len(Batch(a=[1, 2, 3], b={"c": {}})) == 3
    assert len(Batch(a=[1, 2, 3]).get_keys()) != 0
    b = Batch({"a": [4, 4], "b": [5, 5]}, c=[None, None])
    assert b.c.dtype == object
    b = Batch(d=[None], e=[starmap], f=Batch)
    assert b.d.dtype == b.e.dtype == object
    assert b.f == Batch
    b = Batch()
    b.update()
    assert len(b.get_keys()) == 0
    b.update(c=[3, 5])
    assert np.allclose(b.c, [3, 5])
    # mimic the behavior of dict.update, where kwargs can overwrite keys
    b.update({"a": 2}, a=3)
    assert "a" in b
    assert b.a == 3
    assert b.pop("a") == 3
    assert "a" not in b
    with pytest.raises(AssertionError):
        Batch({1: 2})
    batch = Batch(a=[torch.ones(3), torch.ones(3)])
    assert Batch(a=[np.zeros((2, 3)), np.zeros((3, 3))]).a.dtype == object
    with pytest.raises(TypeError):
        Batch(a=[np.zeros((3, 2)), np.zeros((3, 3))])
    with pytest.raises(TypeError):
        Batch(a=[torch.zeros((2, 3)), torch.zeros((3, 3))])
    with pytest.raises(TypeError, match="heterogeneous"):
        Batch(a=[torch.ones(2), None])
    assert torch.allclose(batch.a, torch.ones(2, 3))
    batch.cat_(batch)
    assert torch.allclose(batch.a, torch.ones(4, 3))
    Batch(a=[])
    batch = Batch(obs=[0], np=np.zeros([3, 4]))
    assert batch.obs == batch["obs"]
    batch.obs = [1]
    assert batch.obs == [1]
    batch.cat_(batch)
    assert np.allclose(batch.obs, [1, 1])
    assert batch.np.shape == (6, 4)
    assert np.allclose(batch[0].obs, batch[1].obs)
    batch.obs = np.arange(5)
    for i, b in enumerate(batch.split(1, shuffle=False)):
        if i != 5:
            assert b.obs == batch[i].obs
        else:
            with pytest.raises(AttributeError):
                batch[i].obs  # noqa: B018
            with pytest.raises(AttributeError):
                b.obs  # noqa: B018
    print(batch)
    batch = Batch(a=np.arange(10))
    with pytest.raises(AssertionError):
        list(batch.split(0))
    data = [
        (1, False, [[0], [1], [2], [3], [4], [5], [6], [7], [8], [9]]),
        (1, True, [[0], [1], [2], [3], [4], [5], [6], [7], [8], [9]]),
        (3, False, [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9]]),
        (3, True, [[0, 1, 2], [3, 4, 5], [6, 7, 8, 9]]),
        (5, False, [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
        (5, True, [[0, 1, 2, 3, 4], [5, 6, 7, 8, 9]]),
        (7, False, [[0, 1, 2, 3, 4, 5, 6], [7, 8, 9]]),
        (7, True, [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]),
        (10, False, [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]),
        (10, True, [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]),
        (15, False, [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]),
        (15, True, [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]),
        (100, False, [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]),
        (100, True, [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9]]),
    ]
    for size, merge_last, result in data:
        bs = list(batch.split(size, shuffle=False, merge_last=merge_last))
        assert [bs[i].a.tolist() for i in range(len(bs))] == result
    batch_dict = {"b": np.array([1.0]), "c": 2.0, "d": torch.Tensor([3.0])}
    batch_item = Batch({"a": [batch_dict]})[0]
    assert isinstance(batch_item.a.b, np.ndarray)
    assert batch_item.a.b == batch_dict["b"]
    assert isinstance(batch_item.a.c, float)
    assert batch_item.a.c == batch_dict["c"]
    assert isinstance(batch_item.a.d, torch.Tensor)
    assert batch_item.a.d == batch_dict["d"]
    batch2 = Batch(a=[{"b": np.float64(1.0), "c": np.zeros(1), "d": Batch(e=np.array(3.0))}])
    assert len(batch2) == 1
    assert Batch().shape == []
    assert Batch(a=1).shape == []
    assert Batch(a={1, 2}).shape == []
    assert batch2.shape[0] == 1
    assert "a" in batch2
    assert all(i in batch2.a for i in "bcd")
    with pytest.raises(IndexError):
        batch2[-2]
    with pytest.raises(IndexError):
        batch2[1]
    assert batch2[0].shape == []
    with pytest.raises(IndexError):
        batch2[0][0]
    with pytest.raises(TypeError):
        len(batch2[0])
    assert isinstance(batch2[0].a.c, np.ndarray)
    assert isinstance(batch2[0].a.b, float)
    assert isinstance(batch2[0].a.d.e, float)
    batch2_from_list = Batch(list(batch2))
    batch2_from_comp = Batch(list(batch2))
    assert batch2_from_list.a.b == batch2.a.b
    assert batch2_from_list.a.c == batch2.a.c
    assert batch2_from_list.a.d.e == batch2.a.d.e
    assert batch2_from_comp.a.b == batch2.a.b
    assert batch2_from_comp.a.c == batch2.a.c
    assert batch2_from_comp.a.d.e == batch2.a.d.e
    for batch_slice in [batch2[slice(0, 1)], batch2[:1], batch2[0:]]:
        assert batch_slice.a.b == batch2.a.b
        assert batch_slice.a.c == batch2.a.c
        assert batch_slice.a.d.e == batch2.a.d.e
    batch2.a.d.f = {}
    batch2_sum = (batch2 + 1.0) * 2  # type: ignore  # __add__ supports Number as input type
    assert batch2_sum.a.b == (batch2.a.b + 1.0) * 2
    assert batch2_sum.a.c == (batch2.a.c + 1.0) * 2
    assert batch2_sum.a.d.e == (batch2.a.d.e + 1.0) * 2
    assert len(batch2_sum.a.d.f.get_keys()) == 0
    with pytest.raises(TypeError):
        batch2 += [1]  # type: ignore  # error is raised explicitly
    batch3 = Batch(a={"c": np.zeros(1), "d": Batch(e=np.array([0.0]), f=np.array([3.0]))})
    batch3.a.d[0] = {"e": 4.0}
    assert batch3.a.d.e[0] == 4.0
    batch3.a.d[0] = Batch(f=5.0)
    assert batch3.a.d.f[0] == 5.0
    with pytest.raises(ValueError):
        batch3.a.d[0] = Batch(f=5.0, g=0.0)
    with pytest.raises(ValueError):
        batch3[0] = Batch(a={"c": 2, "e": 1})
    # auto convert
    batch4 = Batch(a=np.array(["a", "b"]))
    assert batch4.a.dtype == object  # auto convert to object
    batch4.update(a=np.array(["c", "d"]))
    assert list(batch4.a) == ["c", "d"]
    assert batch4.a.dtype == object  # auto convert to object
    batch5 = Batch(a=np.array([{"index": 0}]))
    assert isinstance(batch5.a, Batch)
    assert np.allclose(batch5.a.index, [0])
    # We use setattr b/c the setattr of Batch will actually change the type of the field that is being set!
    # However, mypy would not understand this, and rightly expect that batch.b = some_array would lead to
    # batch.b being an array (which it is not, it's turned into a Batch instead)
    batch5.b = np.array([{"index": 1}])
    batch5.b = cast(Batch, batch5.b)
    assert isinstance(batch5.b, Batch)
    assert np.allclose(batch5.b.index, [1])

    # None is a valid object and can be stored in Batch
    a = Batch.stack([Batch(a=None), Batch(b=None)])
    assert a.a[0] is None
    assert a.a[1] is None
    assert a.b[0] is None
    assert a.b[1] is None

    # nx.Graph corner case
    assert Batch(a=np.array([nx.Graph(), nx.Graph()], dtype=object)).a.dtype == object
    g1 = nx.Graph()
    g1.add_nodes_from(list(range(10)))
    g2 = nx.Graph()
    g2.add_nodes_from(list(range(20)))
    assert Batch(a=np.array([g1, g2], dtype=object)).a.dtype == object


def test_batch_over_batch() -> None:
    batch = Batch(a=[3, 4, 5], b=[4, 5, 6])
    batch2 = Batch({"c": [6, 7, 8], "b": batch})
    batch2.b.b[-1] = 0
    print(batch2)
    for k, v in batch2.items():
        assert np.all(batch2[k] == v)
    assert batch2[-1].b.b == 0
    batch2.cat_(Batch(c=[6, 7, 8], b=batch))
    assert np.allclose(batch2.c, [6, 7, 8, 6, 7, 8])
    assert np.allclose(batch2.b.a, [3, 4, 5, 3, 4, 5])
    assert np.allclose(batch2.b.b, [4, 5, 0, 4, 5, 0])
    batch2.update(batch2.b, six=[6, 6, 6])
    assert np.allclose(batch2.c, [6, 7, 8, 6, 7, 8])
    assert np.allclose(batch2.a, [3, 4, 5, 3, 4, 5])
    assert np.allclose(batch2.b, [4, 5, 0, 4, 5, 0])
    assert np.allclose(batch2.six, [6, 6, 6])
    d = {"a": [3, 4, 5], "b": [4, 5, 6]}
    batch3 = Batch(c=[6, 7, 8], b=d)
    batch3.cat_(Batch(c=[6, 7, 8], b=d))
    assert np.allclose(batch3.c, [6, 7, 8, 6, 7, 8])
    assert np.allclose(batch3.b.a, [3, 4, 5, 3, 4, 5])
    assert np.allclose(batch3.b.b, [4, 5, 6, 4, 5, 6])
    batch4 = Batch(({"a": {"b": np.array([1.0])}},))
    assert batch4.a.b.ndim == 2
    assert batch4.a.b[0, 0] == 1.0
    # advanced slicing
    batch5 = Batch(a=[[1, 2]], b={"c": np.zeros([3, 2, 1])})
    assert batch5.shape == [1, 2]
    with pytest.raises(IndexError):
        batch5[2]
    with pytest.raises(IndexError):
        batch5[:, 3]
    with pytest.raises(IndexError):
        batch5[:, :, -1]
    batch5[:, -1] += np.int_(1)
    assert np.allclose(batch5.a, [1, 3])
    assert np.allclose(batch5.b.c.squeeze(), [[0, 1]] * 3)
    with pytest.raises(ValueError):
        batch5[:, -1] = 1
    batch5[:, 0] = {"a": -1}
    assert np.allclose(batch5.a, [-1, 3])
    assert np.allclose(batch5.b.c.squeeze(), [[0, 1]] * 3)


def test_batch_cat_and_stack() -> None:
    # test cat with compatible keys
    b1 = Batch(a=[{"b": np.float64(1.0), "d": Batch(e=np.array(3.0))}])
    b2 = Batch(a=[{"b": np.float64(4.0), "d": {"e": np.array(6.0)}}])
    b12_cat_out = Batch.cat([b1, b2])
    b12_cat_in = copy.deepcopy(b1)
    b12_cat_in.cat_(b2)
    assert np.all(b12_cat_in.a.d.e == b12_cat_out.a.d.e)
    assert isinstance(b12_cat_in.a.d.e, np.ndarray)
    assert b12_cat_in.a.d.e.ndim == 1
    with pytest.raises(ValueError):
        Batch(a=Batch(b=[1])).cat_(Batch(a=Batch(c=[2])))

    a = Batch(a=Batch(a=np.random.randn(3, 4)))
    a_empty = Batch(a=Batch(a=Batch()))
    assert np.allclose(
        np.concatenate([a.a.a, a.a.a]),
        Batch.cat([a, a_empty, a]).a.a,
    )

    # test cat with lens infer
    a = Batch(a=Batch(a=np.random.randn(3, 4), t=Batch()), b=np.random.randn(3, 4))
    b = Batch(a=Batch(a=Batch(), t=Batch()), b=np.random.randn(3, 4))
    ans = Batch.cat([a, b, a])
    assert np.allclose(ans.a.a, np.concatenate([a.a.a, np.zeros((3, 4)), a.a.a]))
    assert np.allclose(ans.b, np.concatenate([a.b, b.b, a.b]))
    assert len(ans.a.t.get_keys()) == 0

    b1.stack_([b2])
    assert isinstance(b1.a.d.e, np.ndarray)
    assert b1.a.d.e.ndim == 2

    # Reserved keys stay empty and tensor views retain their gradients.
    values = torch.rand(7, 3, requires_grad=True)
    b1 = Batch(a=Batch(), b=values[:3], common=Batch(c=np.random.rand(3, 5)))
    b2 = Batch(a=Batch(), b=values[3:], common=Batch(c=np.random.rand(4, 5)))
    test = Batch.cat([b1, b2])
    assert len(test.a.get_keys()) == 0
    np.testing.assert_array_equal(test.common.c, np.concatenate([b1.common.c, b2.common.c]))
    torch.testing.assert_close(test.b, values)
    test.b.sum().backward()
    torch.testing.assert_close(values.grad, torch.ones_like(values))

    # test stack with compatible keys
    b3 = Batch(a=np.zeros((3, 4)), b=torch.ones((2, 5)), c=Batch(d=[[1], [2]]))
    b4 = Batch(a=np.ones((3, 4)), b=torch.ones((2, 5)), c=Batch(d=[[0], [3]]))
    b34_stack = Batch.stack((b3, b4), axis=1)
    assert np.all(b34_stack.a == np.stack((b3.a, b4.a), axis=1))
    assert np.all(b34_stack.c.d == list(map(list, zip(b3.c.d, b4.c.d, strict=True))))
    b5_dict = np.array([{"a": False, "b": {"c": 2.0, "d": 1.0}}, {"a": True, "b": {"c": 3.0}}])
    b5 = Batch(b5_dict)
    assert b5.a[0] == np.array(False)
    assert b5.a[1] == np.array(True)
    assert np.all(b5.b.c == np.stack([e["b"]["c"] for e in b5_dict], axis=0))
    assert b5.b.d[0] == b5_dict[0]["b"]["d"]
    assert b5.b.d[1] == 0.0

    # test stack with incompatible keys
    a = Batch(a=1, b=2, c=3)
    b = Batch(a=4, b=5, d=6)
    c = Batch(c=7, b=6, d=9)
    d = Batch.stack([a, b, c])
    assert np.allclose(d.a, [1, 4, 0])
    assert np.allclose(d.b, [2, 5, 6])
    assert np.allclose(d.c, [3, 0, 7])
    assert np.allclose(d.d, [0, 6, 9])

    # test stack with empty Batch()
    assert len(Batch.stack([Batch(), Batch(), Batch()]).get_keys()) == 0
    a = Batch(a=1, b=2, c=3, d=Batch(), e=Batch())
    b = Batch(a=4, b=5, d=6, e=Batch())
    c = Batch(c=7, b=6, d=9, e=Batch())
    d = Batch.stack([a, b, c])
    assert np.allclose(d.a, [1, 4, 0])
    assert np.allclose(d.b, [2, 5, 6])
    assert np.allclose(d.c, [3, 0, 7])
    assert np.allclose(d.d, [0, 6, 9])
    assert len(d.e.get_keys()) == 0
    b1 = Batch(a=Batch(), common=Batch(c=np.random.rand(4, 5)))
    b2 = Batch(b=Batch(), common=Batch(c=np.random.rand(4, 5)))
    test = Batch.stack([b1, b2], axis=-1)
    assert len(test.a.get_keys()) == 0
    assert len(test.b.get_keys()) == 0
    assert np.allclose(test.common.c, np.stack([b1.common.c, b2.common.c], axis=-1))

    b1 = Batch(a=np.random.rand(4, 4), common=Batch(c=np.random.rand(4, 5)))
    b2 = Batch(b=torch.rand(4, 6), common=Batch(c=np.random.rand(4, 5)))
    test = Batch.stack([b1, b2])
    ans = Batch(
        a=np.stack([b1.a, np.zeros((4, 4))]),
        b=torch.stack([torch.zeros(4, 6), b2.b]),
        common=Batch(c=np.stack([b1.common.c, b2.common.c])),
    )
    assert np.allclose(test.a, ans.a)
    assert torch.allclose(test.b, ans.b)
    assert np.allclose(test.common.c, ans.common.c)

    # test with illegal input format
    with pytest.raises(ValueError):
        Batch.cat([[Batch(a=1)], [Batch(a=1)]])  # type: ignore  # cat() tested with invalid inp
    with pytest.raises(ValueError):
        Batch.stack([[Batch(a=1)], [Batch(a=1)]])  # type: ignore # stack() tested with invalid inp

    # exceptions
    batch_cat: Batch = Batch.cat([])
    assert len(batch_cat.get_keys()) == 0
    batch_stack: Batch = Batch.stack([])
    assert len(batch_stack.get_keys()) == 0
    b1 = Batch(e=[4, 5], d=6)
    b2 = Batch(e=[4, 6])
    with pytest.raises(ValueError):
        Batch.cat([b1, b2])
    with pytest.raises(ValueError):
        b1.stack_([b2], axis=1)
    assert b1 == Batch(e=[4, 5], d=6)


@pytest.mark.filterwarnings("error::UserWarning")
def test_stack_aligns_sparse_info_with_observations() -> None:
    batch = Batch(
        obs=[10, 20, 30, 40, 50],
        info=[
            {},
            {"tag": 1, "extra": {"id": "1"}},
            Batch(),
            {"tag": 2.5, "extra": {"id": 1, "a": 7}},
            {},
        ],
    )
    pairs = [(row.obs, row.info.tag) for row in batch]
    assert pairs == [(10, 0), (20, 1), (30, 0), (40, 2.5), (50, 0)]
    assert batch.info.extra.a.tolist() == [0, 0, 0, 7, 0]
    assert batch.info.extra.id.tolist() == [None, "1", None, 1, None]


def test_stack_preserves_large_integer_ids() -> None:
    low, high = 2**63 - 1, 2**63
    batch = Batch([{"id": np.int64(low)}, {}, {"id": np.uint64(high)}])
    assert batch.id.tolist() == [low, 0, high]
    assert copy.copy(batch[:0]).id.shape == (0,)


def test_add_batches_by_key() -> None:
    first = Batch(a=[1.0], b=[10.0], c={"x": [1.0], "y": [2.0]}, info={})
    second = Batch(b=[100.0], a=[1000.0], c={"y": [20.0], "x": [10.0]}, info={"id": [7]})
    expected = Batch(a=[1001.0], b=[110.0], c={"x": [11.0], "y": [22.0]}, info={}).to_dict()
    assert not DeepDiff((first + second).to_dict(), expected)

    view = first[:]
    view += second
    assert not DeepDiff(view.to_dict(), expected)
    assert not DeepDiff(first.to_dict(), expected)


@pytest.mark.parametrize("fields", [{}, {"other": {"x": [5]}}, {"info": {"y": [5]}}])
def test_add_rejects_different_keys(fields: dict) -> None:
    rows = Batch(rew=[1, 2], info={"x": [3, 4]})
    bad = Batch(rew=[10], **fields)
    with pytest.raises(ValueError, match="different keys"):
        rows[:1] + bad
    with pytest.raises(ValueError, match="different keys"):
        rows[:1] += bad
    assert rows.rew.tolist() == [1, 2]
    rows[:1] += Batch(rew=[10], info={"x": [5]})
    assert rows.rew.tolist() == [11, 2]
    assert rows.info.x.tolist() == [8, 4]


def test_iadd_uses_nested_override_result() -> None:
    class Accumulator(Batch):
        def __iadd__(self, rhs: Any) -> "Accumulator":  # type: ignore[misc]
            return Accumulator(total=self.total + rhs.delta.sum())

    left = Batch(stats=Accumulator(total=[10]))
    left += Batch(stats={"delta": [1, 2]})
    assert left.stats.total.tolist() == [13]


def test_stack_in_place_includes_empty_rows() -> None:
    batch = Batch(x=1)
    batch.stack_([{}])
    assert batch.x.tolist() == [1, 0]

    value = torch.tensor(2.5, requires_grad=True)
    batch = Batch(x=torch.tensor(1), y=1, optional=None)
    batch.stack_([{}, {"x": value, "y": None, "optional": value}])
    batch = copy.copy(batch)
    assert batch.y.tolist() == [1, None, None]
    torch.testing.assert_close(batch.x, torch.tensor([1, 0, 2.5]))
    columns = Batch.stack([Batch(x=batch.x), Batch(x=batch.optional)], axis=1)
    assert columns.x[2, 1] is value
    (columns.x[2, 0] + columns.x[2, 1]).backward()
    torch.testing.assert_close(value.grad, torch.tensor(2.0))


def test_stack_keeps_unequal_array_shapes() -> None:
    first = np.arange(6).reshape(3, 2)
    last = np.arange(3).reshape(3, 1)
    with pytest.warns(UserWarning, match="different shape"):
        batch = Batch([{"x": first}, {}, {"x": last}])
    np.testing.assert_equal(batch.x.tolist(), [first, None, last])
    with pytest.raises(ValueError):
        Batch.stack([{"x": first}, {"x": last}], axis=1)


def test_utils_to_torch_numpy() -> None:
    batch = Batch(
        a=np.float64(1.0),
        b=Batch(c=np.ones((1,), dtype=np.float32), d=torch.ones((1,), dtype=torch.float64)),
    )
    a_torch_float = to_torch(batch.a, dtype=torch.float32)
    assert a_torch_float.dtype == torch.float32
    a_torch_double = to_torch(batch.a, dtype=torch.float64)
    assert a_torch_double.dtype == torch.float64
    batch_torch_float = to_torch(batch, dtype=torch.float32)
    assert batch_torch_float.a.dtype == torch.float64
    assert batch_torch_float.b.c.dtype == torch.float32
    assert batch_torch_float.b.d.dtype == torch.float32
    data_list = [float("nan"), 1]
    data_list_torch = to_torch(data_list)
    assert data_list_torch.dtype == torch.float64
    data_list_2 = [np.random.rand(3, 3), np.random.rand(3, 3)]
    data_list_2_torch = to_torch(data_list_2)
    assert data_list_2_torch.shape == (2, 3, 3)
    assert np.allclose(to_numpy(to_torch(data_list_2)), data_list_2)
    data_list_3 = [np.zeros((3, 2)), np.zeros((3, 3))]
    data_list_3_torch = [torch.zeros((3, 2)), torch.zeros((3, 3))]
    with pytest.raises(TypeError):
        to_torch(data_list_3)
    with pytest.raises(TypeError):
        to_numpy(data_list_3_torch)
    data_list_4 = [np.zeros((2, 3)), np.zeros((3, 3))]
    data_list_4_torch = [torch.zeros((2, 3)), torch.zeros((3, 3))]
    with pytest.raises(TypeError):
        to_torch(data_list_4)
    with pytest.raises(TypeError):
        to_numpy(data_list_4_torch)
    data_list_5 = [np.zeros(2), np.zeros((3, 3))]
    data_list_5_torch = [torch.zeros(2), torch.zeros((3, 3))]
    with pytest.raises(TypeError):
        to_torch(data_list_5)
    with pytest.raises(TypeError):
        to_numpy(data_list_5_torch)
    data_array = np.random.rand(3, 2, 2)
    data_empty_tensor = to_torch(data_array[[]])
    assert isinstance(data_empty_tensor, torch.Tensor)
    assert data_empty_tensor.shape == (0, 2, 2)
    data_empty_array = to_numpy(data_empty_tensor)
    assert isinstance(data_empty_array, np.ndarray)
    assert data_empty_array.shape == (0, 2, 2)
    assert np.allclose(to_numpy(to_torch(data_array)), data_array)
    # additional test for to_numpy, for code-coverage
    assert isinstance(to_numpy(1), np.ndarray)
    assert isinstance(to_numpy(1.0), np.ndarray)
    assert isinstance(to_numpy({"a": torch.tensor(1)})["a"], np.ndarray)
    assert isinstance(to_numpy(Batch(a=torch.tensor(1))).a, np.ndarray)
    assert to_numpy(None).item() is None
    assert to_numpy(to_numpy).item() == to_numpy
    # additional test for to_torch, for code-coverage
    assert isinstance(to_torch(1), torch.Tensor)
    assert to_torch(1).dtype in (torch.int64, torch.int32)
    assert to_torch(1.0).dtype == torch.float64
    assert isinstance(to_torch({"a": [1]})["a"], torch.Tensor)
    with pytest.raises(TypeError):
        to_torch(None)
    with pytest.raises(TypeError):
        to_torch(np.array([{}, "2"]))


def test_batch_pickle() -> None:
    batch = Batch(obs=Batch(a=0.0, c=torch.Tensor([1.0, 2.0])), np=np.zeros([3, 4]))
    batch_pk = pickle.loads(pickle.dumps(batch))
    assert batch.obs.a == batch_pk.obs.a
    assert torch.all(batch.obs.c == batch_pk.obs.c)
    assert np.all(batch.np == batch_pk.np)


def test_batch_copy() -> None:
    batch = Batch(a=np.array([3, 4, 5]), b=np.array([4, 5, 6]))
    batch2 = Batch({"c": np.array([6, 7, 8]), "b": batch})
    orig_c_addr = batch2.c.__array_interface__["data"][0]
    orig_b_a_addr = batch2.b.a.__array_interface__["data"][0]
    orig_b_b_addr = batch2.b.b.__array_interface__["data"][0]
    # test with copy=False
    batch3 = Batch(copy=False, **batch2)
    curr_c_addr = batch3.c.__array_interface__["data"][0]
    curr_b_a_addr = batch3.b.a.__array_interface__["data"][0]
    curr_b_b_addr = batch3.b.b.__array_interface__["data"][0]
    assert batch2.c is batch3.c
    assert batch2.b is batch3.b
    assert batch2.b.a is batch3.b.a
    assert batch2.b.b is batch3.b.b
    assert orig_c_addr == curr_c_addr
    assert orig_b_a_addr == curr_b_a_addr
    assert orig_b_b_addr == curr_b_b_addr
    # test with copy=True
    batch3 = Batch(copy=True, **batch2)
    curr_c_addr = batch3.c.__array_interface__["data"][0]
    curr_b_a_addr = batch3.b.a.__array_interface__["data"][0]
    curr_b_b_addr = batch3.b.b.__array_interface__["data"][0]
    assert batch2.c is not batch3.c
    assert batch2.b is not batch3.b
    assert batch2.b.a is not batch3.b.a
    assert batch2.b.b is not batch3.b.b
    assert orig_c_addr != curr_c_addr
    assert orig_b_a_addr != curr_b_a_addr
    assert orig_b_b_addr != curr_b_b_addr


def test_batch_empty() -> None:
    b5_dict = np.array([{"a": False, "b": {"c": 2.0, "d": 1.0}}, {"a": True, "b": {"c": 3.0}}])
    b5 = Batch(b5_dict)
    b5[1] = Batch.empty(b5[0])
    assert np.allclose(b5.a, [False, False])
    assert np.allclose(b5.b.c, [2, 0])
    assert np.allclose(b5.b.d, [1, 0])
    data = Batch(
        a=[False, True],
        b={
            "c": np.array([2.0, "st"], dtype=object),
            "d": [1, None],
            "e": [2.0, float("nan")],
        },
        c=np.array([1, 3, 4], dtype=int),
        t=torch.tensor([4, 5, 6, 7.0]),
    )
    data[-1] = Batch.empty(data[1])
    assert np.allclose(data.c, [1, 3, 0])
    assert np.allclose(data.a, [False, False])
    assert list(data.b.c) == [2.0, None]
    assert list(data.b.d) == [1, None]
    assert np.allclose(data.b.e, [2, 0])
    assert torch.allclose(data.t, torch.tensor([4, 5, 6, 0.0]))
    data[0].empty_()  # which will fail in a, b.c, b.d, b.e, c
    assert torch.allclose(data.t, torch.tensor([0.0, 5, 6, 0]))
    data.empty_(index=0)
    assert np.allclose(data.c, [0, 3, 0])
    assert list(data.b.c) == [None, None]
    assert list(data.b.d) == [None, None]
    assert list(data.b.e) == [0, 0]
    b0 = Batch()
    b0.empty_()
    assert b0.shape == []


def test_batch_standard_compatibility() -> None:
    batch = Batch(a=np.array([[1.0, 2.0], [3.0, 4.0]]), b=Batch(), c=np.array([5.0, 6.0]))
    batch_mean = np.mean(batch)
    assert isinstance(batch_mean, Batch)  # type: ignore  # mypy doesn't know but it works, cf. `batch.rst`
    assert sorted(batch_mean.get_keys()) == ["a", "b", "c"]  # type: ignore
    with pytest.raises(TypeError):
        len(batch_mean)
    assert np.all(batch_mean.a == np.mean(batch.a, axis=0))
    assert batch_mean.c == np.mean(batch.c, axis=0)
    with pytest.raises(IndexError):
        Batch()[0]


class TestBatchEquality:
    @staticmethod
    def test_keys_different() -> None:
        batch1 = Batch(a=[1, 2], b=[100, 50])
        batch2 = Batch(b=[1, 2], c=[100, 50])
        assert batch1 != batch2

    @staticmethod
    def test_keys_missing() -> None:
        batch1 = Batch(a=[1, 2], b=[2, 3, 4])
        batch2 = Batch(a=[1, 2], b=[2, 3, 4])
        batch2.pop("b")
        assert batch1 != batch2

    @staticmethod
    def test_types_keys_different() -> None:
        batch1 = Batch(a=[1, 2, 3], b=[4, 5])
        batch2 = Batch(a=[1, 2, 3], b=Batch(a=[4, 5]))
        assert batch1 != batch2

    @staticmethod
    def test_array_types_different() -> None:
        batch1 = Batch(a=[1, 2, 3], b=np.array([4, 5]))
        batch2 = Batch(a=[1, 2, 3], b=torch.Tensor([4, 5]))
        assert batch1 != batch2

    @staticmethod
    def test_nested_values_different() -> None:
        batch1 = Batch(a=Batch(a=[1, 2, 3]), b=[4, 5])
        batch2 = Batch(a=Batch(a=[1, 2, 4]), b=[4, 5])
        assert batch1 != batch2

    @staticmethod
    def test_nested_shapes_different() -> None:
        batch1 = Batch(a=Batch(a=[1, 2, 3]), b=[4, 5])
        batch2 = Batch(a=Batch(a=[1, 4]), b=[4, 5])
        assert batch1 != batch2

    @staticmethod
    def test_array_scalars() -> None:
        batch1 = Batch(a={"b": 1})
        batch2 = Batch(a={"b": 1})
        assert batch1 == batch2

        batch3 = Batch(a={"c": 2})
        assert batch1 != batch3

        batch4 = Batch(b={"b": 1})
        assert batch1 != batch4

        batch5 = Batch(a={"b": 10})
        assert batch1 != batch5

        batch6 = Batch(a={"b": [1]})
        assert batch1 == batch6

        batch7 = Batch(a=1, b=5)
        batch8 = Batch(a=1, b=5)
        assert batch7 == batch8

    @staticmethod
    def test_slice_equal() -> None:
        batch1 = Batch(a=[1, 2, 3])
        assert batch1[:2] == batch1[:2]

    @staticmethod
    def test_slice_ellipsis_equal() -> None:
        batch1 = Batch(a=Batch(a=[1, 2, 3]), b=[4, 5], c=[100, 1001, 2000])
        assert batch1[..., 1:] == batch1[..., 1:]

    @staticmethod
    def test_empty_batches() -> None:
        assert Batch() == Batch()

    @staticmethod
    def test_different_order_keys() -> None:
        assert Batch(a=1, b=2) == Batch(b=2, a=1)

    @staticmethod
    def test_tuple_and_list_types() -> None:
        assert Batch(a=(1, 2)) == Batch(a=[1, 2])

    @staticmethod
    def test_subbatch_dict_and_batch_types() -> None:
        assert Batch(a={"x": 1}) == Batch(a=Batch(x=1))


class TestBatchToDict:
    @staticmethod
    def test_to_dict_empty_batch_no_recurse() -> None:
        batch = Batch()
        expected: dict[Any, Any] = {}
        assert batch.to_dict() == expected

    @staticmethod
    def test_to_dict_with_simple_values_recurse() -> None:
        batch = Batch(a=1, b="two", c=np.array([3, 4]))
        expected = {"a": np.asanyarray(1), "b": "two", "c": np.array([3, 4])}
        assert not DeepDiff(batch.to_dict(recursive=True), expected)

    @staticmethod
    def test_to_dict_simple() -> None:
        batch = Batch(a=1, b="two")
        expected = {"a": np.asanyarray(1), "b": "two"}
        assert batch.to_dict() == expected

    @staticmethod
    def test_to_dict_nested_batch_no_recurse() -> None:
        nested_batch = Batch(c=3)
        batch = Batch(a=1, b=nested_batch)
        expected = {"a": np.asanyarray(1), "b": nested_batch}
        assert not DeepDiff(batch.to_dict(recursive=False), expected)

    @staticmethod
    def test_to_dict_nested_batch_recurse() -> None:
        nested_batch = Batch(c=3)
        batch = Batch(a=1, b=nested_batch)
        expected = {"a": np.asanyarray(1), "b": {"c": np.asanyarray(3)}}
        assert not DeepDiff(batch.to_dict(recursive=True), expected)

    @staticmethod
    def test_to_dict_multiple_nested_batch_recurse() -> None:
        nested_batch = Batch(c=Batch(e=3), d=[100, 200, 300])
        batch = Batch(a=1, b=nested_batch)
        expected = {
            "a": np.asanyarray(1),
            "b": {"c": {"e": np.asanyarray(3)}, "d": np.array([100, 200, 300])},
        }
        assert not DeepDiff(batch.to_dict(recursive=True), expected)

    @staticmethod
    def test_to_dict_array() -> None:
        batch = Batch(a=np.array([1, 2, 3]))
        expected = {"a": np.array([1, 2, 3])}
        assert not DeepDiff(batch.to_dict(), expected)

    @staticmethod
    def test_to_dict_nested_batch_with_array() -> None:
        nested_batch = Batch(c=np.array([4, 5]))
        batch = Batch(a=1, b=nested_batch)
        expected = {"a": np.asanyarray(1), "b": {"c": np.array([4, 5])}}
        assert not DeepDiff(batch.to_dict(recursive=True), expected)

    @staticmethod
    def test_to_dict_torch_tensor() -> None:
        t1 = torch.tensor([1.0, 2.0]).detach().cpu().numpy()
        batch = Batch(a=t1)
        t2 = torch.tensor([1.0, 2.0]).detach().cpu().numpy()
        expected = {"a": t2}
        assert not DeepDiff(batch.to_dict(), expected)

    @staticmethod
    def test_to_dict_nested_batch_with_torch_tensor() -> None:
        nested_batch = Batch(c=torch.tensor([4, 5]).detach().cpu().numpy())
        batch = Batch(a=1, b=nested_batch)
        expected = {
            "a": np.asanyarray(1),
            "b": {"c": torch.tensor([4, 5]).detach().cpu().numpy()},
        }
        assert not DeepDiff(batch.to_dict(recursive=True), expected)


class TestBatchConversions:
    @staticmethod
    def test_to_numpy() -> None:
        batch = Batch(a=1, b=torch.arange(5), c={"d": torch.tensor([1, 2, 3])})
        new_batch = batch.to_numpy()
        assert id(batch) != id(new_batch)
        assert isinstance(batch.b, torch.Tensor)
        assert isinstance(batch.c.d, torch.Tensor)

        assert isinstance(new_batch.b, np.ndarray)
        assert isinstance(new_batch.c.d, np.ndarray)

    @staticmethod
    def test_to_numpy_() -> None:
        batch = Batch(a=1, b=torch.arange(5), c={"d": torch.tensor([1, 2, 3])})
        id_batch = id(batch)
        batch.to_numpy_()
        assert id_batch == id(batch)
        assert isinstance(batch.b, np.ndarray)
        assert isinstance(batch.c.d, np.ndarray)

    @staticmethod
    def test_to_torch() -> None:
        batch = Batch(a=1, b=np.arange(5), c={"d": np.array([1, 2, 3])})
        new_batch = batch.to_torch()
        assert id(batch) != id(new_batch)
        assert isinstance(batch.b, np.ndarray)
        assert isinstance(batch.c.d, np.ndarray)

        assert isinstance(new_batch.b, torch.Tensor)
        assert isinstance(new_batch.c.d, torch.Tensor)

    @staticmethod
    def test_to_torch_() -> None:
        batch = Batch(a=1, b=np.arange(5), c={"d": np.array([1, 2, 3])})
        id_batch = id(batch)
        batch.to_torch_()
        assert id_batch == id(batch)
        assert isinstance(batch.b, torch.Tensor)
        assert isinstance(batch.c.d, torch.Tensor)

    @staticmethod
    def test_apply_array_func() -> None:
        batch = Batch(a=1, b=np.arange(3), c={"d": np.array([1, 2, 3])})
        batch_with_max = batch.apply_values_transform(np.max)
        assert np.array_equal(batch_with_max.a, np.array(1))
        assert np.array_equal(batch_with_max.b, np.array(2))
        assert np.array_equal(batch_with_max.c.d, np.array(3))

        batch_array_added = batch.apply_values_transform(lambda x: x + np.array([1, 2, 3]))
        assert np.array_equal(batch_array_added.a, np.array([2, 3, 4]))
        assert np.array_equal(batch_array_added.c.d, np.array([2, 4, 6]))

    @staticmethod
    def test_batch_to_numpy_without_copy() -> None:
        batch = Batch(a=np.ones((1,)), b=Batch(c=np.ones((1,))))
        a_mem_addr_orig = batch.a.__array_interface__["data"][0]
        c_mem_addr_orig = batch.b.c.__array_interface__["data"][0]
        batch.to_numpy_()
        a_mem_addr_new = batch.a.__array_interface__["data"][0]
        c_mem_addr_new = batch.b.c.__array_interface__["data"][0]
        assert a_mem_addr_new == a_mem_addr_orig
        assert c_mem_addr_new == c_mem_addr_orig

    @staticmethod
    def test_batch_from_to_numpy_without_copy() -> None:
        batch = Batch(a=np.ones((1,)), b=Batch(c=np.ones((1,))))
        a_mem_addr_orig = batch.a.__array_interface__["data"][0]
        c_mem_addr_orig = batch.b.c.__array_interface__["data"][0]
        batch.to_torch_()
        batch.to_numpy_()
        a_mem_addr_new = batch.a.__array_interface__["data"][0]
        c_mem_addr_new = batch.b.c.__array_interface__["data"][0]
        assert a_mem_addr_new == a_mem_addr_orig
        assert c_mem_addr_new == c_mem_addr_orig

    @staticmethod
    def test_batch_over_batch_to_torch() -> None:
        batch = Batch(
            a=np.float64(1.0),
            b=Batch(
                c=np.ones((1,), dtype=np.float32),
                d=torch.ones((1,), dtype=torch.float64),
            ),
        )
        batch.b.set_array_at_key(np.array([1]), "e")
        batch.to_torch_()
        assert isinstance(batch.a, torch.Tensor)
        assert isinstance(batch.b.c, torch.Tensor)
        assert isinstance(batch.b.d, torch.Tensor)
        assert isinstance(batch.b.e, torch.Tensor)
        assert batch.a.dtype == torch.float64
        assert batch.b.c.dtype == torch.float32
        assert batch.b.d.dtype == torch.float64
        assert batch.b.e.dtype in (torch.int64, torch.int32)
        batch.to_torch_(dtype=torch.float32)
        assert batch.a.dtype == torch.float32
        assert batch.b.c.dtype == torch.float32
        assert batch.b.d.dtype == torch.float32
        assert batch.b.e.dtype == torch.float32

    @staticmethod
    @pytest.mark.parametrize(
        "dist, expected_batch_shape",
        [
            (Categorical(probs=torch.tensor([0.3, 0.7])), (1,)),
            (Categorical(probs=torch.tensor([[0.3, 0.7], [0.4, 0.6]])), (2,)),
            (Normal(loc=torch.tensor(0.0), scale=torch.tensor(1.0)), (1,)),
            (
                Normal(loc=torch.tensor([0.0, 1.0]), scale=torch.tensor([1.0, 2.0])),
                (2,),
            ),
            (
                Independent(Normal(loc=torch.tensor(0.0), scale=torch.tensor(1.0)), 0),
                (1,),
            ),
            (
                Independent(
                    Normal(loc=torch.tensor([0.0, 1.0]), scale=torch.tensor([1.0, 2.0])),
                    0,
                ),
                (2,),
            ),
        ],
    )
    def test_dist_to_atleast_2d(dist: Distribution, expected_batch_shape: tuple[int]) -> None:
        result = dist_to_atleast_2d(dist)
        assert result.batch_shape == expected_batch_shape

        # Additionally check that the parameters are correctly transformed
        if isinstance(dist, Categorical):
            assert isinstance(result, Categorical)
            assert result.probs.shape[:-1] == expected_batch_shape
        elif isinstance(dist, Normal):
            assert isinstance(result, Normal)
            assert result.loc.shape == expected_batch_shape
            assert result.scale.shape == expected_batch_shape
        elif isinstance(dist, Independent):
            assert isinstance(result, Independent)
            assert result.base_dist.batch_shape == expected_batch_shape

    @staticmethod
    @pytest.mark.parametrize(
        "dist",
        [
            Categorical(probs=torch.tensor([0.3, 0.7])),
            Normal(loc=torch.tensor(0.0), scale=torch.tensor(1.0)),
            Independent(Normal(loc=torch.tensor(0.0), scale=torch.tensor(1.0)), 0),
        ],
    )
    def test_dist_to_atleast_2d_idempotent(dist: Distribution) -> None:
        result1 = dist_to_atleast_2d(dist)
        result2 = dist_to_atleast_2d(result1)
        assert result1 == result2

    @staticmethod
    def test_batch_to_atleast_2d() -> None:
        scalar_batch = Batch(a=1, b=2, dist=Categorical(probs=torch.ones(3)))
        assert scalar_batch.dist.batch_shape == ()
        assert scalar_batch.a.shape == scalar_batch.b.shape == ()
        scalar_batch_2d = scalar_batch.to_at_least_2d()
        assert scalar_batch_2d.dist.batch_shape == (1,)
        assert scalar_batch_2d.a.shape == scalar_batch_2d.b.shape == (1, 1)


class TestAssignment:
    @staticmethod
    def test_assign_full_length_array() -> None:
        batch = Batch(a=[4, 5, 6], b=[7, 8, 9], c={"d": np.array([1, 2, 3])})
        batch.set_array_at_key(np.array([1, 2, 3]), "a")
        batch.set_array_at_key(np.array([4, 5, 6]), "new_key")
        assert np.array_equal(batch.a, np.array([1, 2, 3]))
        assert np.array_equal(batch.new_key, np.array([4, 5, 6]))

        # other keys are not affected
        assert np.array_equal(batch.b, np.array([7, 8, 9]))
        assert np.array_equal(batch.c.d, np.array([1, 2, 3]))

        with pytest.raises(ValueError):
            # wrong length
            batch.set_array_at_key(np.array([1, 2]), "a")

    @staticmethod
    def test_assign_subarray_existing_key() -> None:
        batch = Batch(a=[4, 5, 6], b=[7, 8, 9], c={"d": np.array([1, 2, 3])})
        batch.set_array_at_key(np.array([1, 2]), "a", index=[0, 1])
        assert np.array_equal(batch.a, np.array([1, 2, 6]))
        batch.set_array_at_key(np.array([10, 12]), "a", index=slice(0, 2))
        assert np.array_equal(batch.a, np.array([10, 12, 6]))
        batch.set_array_at_key(np.array([1, 2]), "a", index=[0, 2])
        assert np.array_equal(batch.a, np.array([1, 12, 2]))
        batch.set_array_at_key(np.array([1, 2]), "a", index=[2, 0])
        assert np.array_equal(batch.a, np.array([2, 12, 1]))
        batch.set_array_at_key(np.array([1, 2, 3]), "a", index=[2, 1, 0])
        assert np.array_equal(batch.a, np.array([3, 2, 1]))

        with pytest.raises(IndexError):
            # Index out of bounds
            batch.set_array_at_key(np.array([1, 2]), "a", index=[10, 11])

        # other keys are not affected
        assert np.array_equal(batch.b, np.array([7, 8, 9]))
        assert np.array_equal(batch.c.d, np.array([1, 2, 3]))

    @staticmethod
    def test_assign_subarray_new_key() -> None:
        batch = Batch(a=[4, 5, 6], b=[7, 8, 9], c={"d": np.array([1, 2, 3])})
        batch.set_array_at_key(np.array([1, 2]), "new_key", index=[0, 1], default_value=0)
        assert np.array_equal(batch.new_key, np.array([1, 2, 0]))
        # with float, None can be cast to NaN
        batch.set_array_at_key(np.array([1.0, 2.0]), "new_key2", index=[0, 1])
        assert np.array_equal(batch.new_key2, np.array([1.0, 2.0, np.nan]), equal_nan=True)

    @staticmethod
    def test_isnull() -> None:
        batch = Batch(a=[4, 5, 6], b=[7, 8, None], c={"d": np.array([1, None, 3])})
        batch_isnan = batch.isnull()
        assert not batch_isnan.a.any()
        assert batch_isnan.b[2]
        assert not batch_isnan.b[:2].any()
        assert np.array_equal(batch_isnan.c.d, np.array([False, True, False]))

    @staticmethod
    def test_hasnull() -> None:
        batch = Batch(a=[4, 5, 6], b=[7, 8, None], c={"d": np.array([1, 2, 3])})
        assert batch.hasnull()
        batch = Batch(a=[4, 5, 6], b=[7, 8, 9], c={"d": np.array([1, 2, 3])})
        assert not batch.hasnull()
        batch = Batch(a=[4, 5, 6], c={"d": np.array([1, None, 3])})
        assert batch.hasnull()

    @staticmethod
    def test_dropnull() -> None:
        batch = Batch(a=[4, 5, 6], b=[7, 8, None], c={"d": np.array([None, 2.1, 3.0])})
        assert batch.dropnull() == Batch(
            a=[5],
            b=[8],
            c={"d": np.array([2.1])},
        ).apply_values_transform(
            np.atleast_1d,
        )
        batch2 = Batch(a=[4, 5, 6, 7], b=[7, 8, None, 10], c={"d": np.array([None, 2, 3, 4])})
        assert batch2.dropnull() == Batch(a=[5, 7], b=[8, 10], c={"d": np.array([2, 4])})
        batch_no_nan = Batch(a=[4, 5, 6], b=[7, 8, 9], c={"d": np.array([1, 2, 3])})
        assert batch_no_nan.dropnull() == batch_no_nan

    @staticmethod
    def test_dropnull_keeps_row_shapes() -> None:
        batch = Batch(
            obs=np.array([[1.0, 2.0], [np.nan, 4.0], [5.0, 6.0]]),
            rew=np.array([1.0, 2.0, 3.0]),
            info={
                "frames": np.arange(12).reshape(3, 2, 2),
                "id": np.fromiter([11, 12, np.array([13])], object),
            },
        )
        with pytest.warns(UserWarning, match="different shapes"):
            result = batch.dropnull()
        assert result == batch[[0, 2]]
        assert result.info.id.dtype == object
        assert isinstance(result.info.id[0], int)

    @staticmethod
    def test_dropnull_records() -> None:
        records = np.fromiter([[{"id": 11}], None, [{"id": 13}]], object)
        assert Batch(info=records).dropnull().info.id.tolist() == [[11], [13]]

    @staticmethod
    @pytest.mark.parametrize("leaf", [np.asarray, torch.as_tensor])
    def test_dropnull_event_groups(leaf: Callable[[int], Any]) -> None:
        def event(i: int) -> dict:
            return {"id": leaf(i)}

        same = np.fromiter([[event(1), event(2)], None, [event(3), event(4)]], object)
        assert Batch(events=same).dropnull().events.id.tolist() == [[1, 2], [3, 4]]
        ragged = np.fromiter([[event(1), event(2)], None, [event(3)]], object)
        with pytest.warns(UserWarning, match="different shapes"):
            kept = Batch(events=ragged).dropnull()
        assert [group.tolist() for group in kept.events.id] == [[1, 2], [3]]

    @staticmethod
    def test_dropnull_copies_cells_but_not_opaque_objects() -> None:
        key, frame = object(), np.array([[11]])
        batch = Batch(
            tag=np.array([[key], [None], [key]], object),
            frames=np.fromiter([(frame,), None, (frame, frame)], object),
        )
        with pytest.warns(UserWarning, match="different shapes"):
            result = batch.dropnull()
        result.frames[0][0][0] = 99
        assert frame.item() == 11
        assert result.tag.shape == (2, 1)
        assert result.tag[0, 0] is key


class TestSlicing:
    # TODO: parametrize with other dists
    @staticmethod
    def test_slice_distribution() -> None:
        cat_probs = torch.randint(1, 10, (10, 3))
        dist = Categorical(probs=cat_probs)
        batch = Batch(dist=dist)
        selected_idx = [1, 3]
        sliced_batch = batch[selected_idx]
        sliced_probs = cat_probs[selected_idx]
        assert torch.allclose(sliced_batch.dist.probs, Categorical(probs=sliced_probs).probs)
        assert torch.allclose(
            Categorical(probs=sliced_probs).probs,
            get_sliced_dist(dist, selected_idx).probs,
        )
        # retrieving a single index
        assert torch.allclose(batch[0].dist.probs, dist.probs[0])

    @staticmethod
    def test_getitem_with_int_gives_scalars() -> None:
        batch = Batch(a=[1, 2], b=Batch(c=[3, 4]))
        batch_sliced = batch[0]
        assert batch_sliced.a == np.array(1)
        assert batch_sliced.b.c == np.array(3)

    @staticmethod
    @pytest.mark.parametrize("index", ([0, 1], np.array([0, 1]), torch.tensor([0, 1]), slice(0, 2)))
    def test_getitem_with_slice_gives_subslice(index: IndexType) -> None:
        batch = Batch(a=[1, 2, 3], b=Batch(c=torch.tensor([4, 5, 6])))
        batch_sliced = batch[index]
        assert (batch_sliced.a == batch.a[index]).all()
        assert (batch_sliced.b.c == batch.b.c[index]).all()

    @staticmethod
    def test_len_batch_with_dist() -> None:
        batch_with_dist = Batch(a=[1, 2, 3], dist=Categorical(torch.ones((3, 3))), b=None)
        batch_with_dist_sliced = batch_with_dist[:2]
        assert batch_with_dist_sliced.b is None
        assert len(batch_with_dist_sliced) == 2
        assert np.array_equal(batch_with_dist_sliced.a, np.array([1, 2]))
        assert torch.allclose(
            batch_with_dist_sliced.dist.probs,
            Categorical(torch.ones(2, 3)).probs,
        )

        with pytest.raises(TypeError):
            # scalar batches have no len
            len(batch_with_dist[0])

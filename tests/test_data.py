import pickle

import numpy as np
import pytest
import torch

from tianshou.data import Batch, ReplayBuffer

from .helpers import lake, replay


def test_batch_rows_and_ownership():
    objects = np.empty(3, object)
    objects[:] = [["a"], ["b"], ["c"]]
    b = Batch(obs=torch.arange(3)[:, None], info={"name": objects}, state=([10, 11, 12],))
    b.update({"copy": [0, 0, 0]}, history_len=4)
    other = Batch(b, copy=True)
    assert [row.info["name"] for row in b] == [["a"], ["b"], ["c"]]
    assert b.keys() == {"obs", "info", "state", "copy", "history_len"}
    assert b[0].obs.shape == (1,)
    assert b[torch.tensor([0])].obs.shape == (1, 1)
    for indices in (slice(None, None, -1), np.arange(3)[::-1], [2, 0, 2]):
        rows = b[indices]
        np.testing.assert_array_equal(rows.obs[:, 0], np.arange(3)[indices])
        np.testing.assert_array_equal(rows.obs[:, 0] + 10, rows.state[0])
        assert rows.history_len == 4
    b.info["name"][0].append("edited")
    other = pickle.loads(pickle.dumps(other))
    assert other.info["name"][0] == ["a"]
    assert other["copy"].tolist() == [0, 0, 0]
    with pytest.raises(TypeError):
        Batch(copy=b["copy"])
    assert len(b[[]]) == len(Batch()) == 0
    with pytest.raises(IndexError):
        _ = Batch()[0]


def test_wrapped_stacks_match_full_frames():
    first = np.array([0, 10, 11, 0, 1, 20, 2], np.uint8)
    last = np.array([0, 11, 12, 1, 2, 21, 3], np.uint8)
    rows = Batch(
        stream=[0, 1, 1, 0, 0, 1, 0],
        obs=np.stack([first, last], 1),
        obs_next=np.stack([last, last + 1], 1),
        act=np.zeros(7),
        terminated=np.zeros(7, np.int64),
        truncated=(last == 12).astype(np.uint64),
        info={"tag": np.array([{"t": i} for i in range(7)], dtype=object)},
    )
    buf = ReplayBuffer(5, stack_num=2, alpha=1)
    buf.add(rows)
    rows.info["tag"][3]["t"] = -1
    buf = pickle.loads(pickle.dumps(buf))
    sample, ids = buf.sample()
    order = [3, 4, 6, 2, 5]
    assert [r.info["tag"]["t"] for r in sample] == order
    np.testing.assert_array_equal(sample.obs, rows.obs[order])
    np.testing.assert_array_equal(sample.obs_next, rows.obs_next[order])
    np.testing.assert_array_equal(ids, np.array(order) % len(buf))
    np.testing.assert_array_equal(buf.prev(ids), ids[[0, 0, 1, 3, 4]])
    np.testing.assert_array_equal(buf.next(ids), ids[[1, 2, 2, 3, 4]])
    sample.info["tag"][0]["t"] = -2
    assert buf[ids[0]].info["tag"]["t"] == 3
    mask = np.isin(np.arange(5), ids[:2])
    np.testing.assert_array_equal(buf.read(mask, ["obs"]).obs, buf[mask].obs)
    # Evict unfinished streams without linking the new ones to their last frames.
    buf.add(Batch(rows, stream=rows.stream + 2))
    np.testing.assert_array_equal(buf[:].obs_next, rows.obs_next[order])


def test_priority_feedback_and_sampling():
    rows = lake()[:3]
    buf = replay(rows, alpha=1)
    buf.update_weight(np.array([0, 1, 0]), torch.tensor([5, -2, 3]))
    buf.set_beta(1)
    assert not hasattr(buf[:], "weight")  # Only random draws carry importance weights.
    np.random.seed(2)
    draws, ids = buf.sample(4096)
    mass = np.array([5, 2, 1])
    freq = np.bincount(ids) / len(draws)
    np.testing.assert_allclose(freq, mass / mass.sum(), atol=0.03)
    np.testing.assert_allclose(draws.weight, 1 / mass[ids], rtol=1e-5)
    buf.update_weight(np.array([0]), [1])
    buf.add(rows[:1])  # replace the oldest row at the current maximum priority
    sample, ids = buf.sample(64)
    np.testing.assert_allclose(sample.weight, np.array([0.5, 0.5, 1])[ids], rtol=1e-5)
    buf.reset()
    with pytest.raises(ValueError):
        buf.sample(1)
    buf.add(rows[:1])
    sample, ids = buf.sample(2)
    assert sample.weight.tolist() == [1, 1] and ids.tolist() == [0, 0]
    assert "buffer_indices" not in sample


def test_replay_rejects_ambiguous_or_destructive_writes():
    rows = lake()
    buf = ReplayBuffer(len(rows) + 1, alpha=1)
    buf.add(rows)
    with pytest.raises(OverflowError):
        buf.add(rows[:2], overwrite=False)  # Only one row fits. Neither should be written.
    for invalid in (buf[:1], Batch(rows, weight=[1] * 5), Batch(act=[0])):
        with pytest.raises(ValueError):
            buf.add(invalid)
    for invalid in (Batch(act=[0]), rows):
        with pytest.raises(ValueError):
            ReplayBuffer(5, stack_num=3).add(invalid)
    for ids in ([False], [[0]], [len(buf)]):
        with pytest.raises(IndexError):
            _ = buf[np.asarray(ids)]
    with pytest.raises(ValueError):
        buf.sample(history_len=0)
    with pytest.raises(IndexError):
        buf.update_weight(np.array([-1]), [1])
    for ids, errors in (([0.5], [2]), ([0], [np.nan]), ([0, 1], [1])):
        with pytest.raises(ValueError):
            buf.update_weight(np.array(ids), errors)
    with pytest.raises(ValueError):
        buf.set_beta(np.nan)
    assert buf[:].act.tolist() == rows.act.tolist()
    assert (buf.sample(10)[0].weight == 1).all()

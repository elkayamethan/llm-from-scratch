import pytest

from data import ResumableSampler


def test_len_ignores_start_index() -> None:
    s = ResumableSampler(10, seed=1)
    s.set_epoch(0, start_index=7)
    assert len(s) == 10


def test_same_seed_and_epoch_same_permutation() -> None:
    a = ResumableSampler(100, seed=3)
    b = ResumableSampler(100, seed=3)
    a.set_epoch(2)
    b.set_epoch(2)
    assert list(a) == list(b)
    assert sorted(a) == list(range(100))


def test_epochs_differ() -> None:
    s = ResumableSampler(100, seed=3)
    s.set_epoch(0)
    e0 = list(s)
    s.set_epoch(1)
    assert list(s) != e0


def test_seeds_differ() -> None:
    a = ResumableSampler(100, seed=0)
    b = ResumableSampler(100, seed=1)
    a.set_epoch(1)
    b.set_epoch(0)
    assert list(a) != list(b)


def test_start_index_yields_tail() -> None:
    s = ResumableSampler(100, seed=3)
    s.set_epoch(4)
    full = list(s)
    s.set_epoch(4, start_index=37)
    assert list(s) == full[37:]


def test_set_epoch_resets_start_index() -> None:
    s = ResumableSampler(100, seed=3)
    s.set_epoch(0, start_index=50)
    s.set_epoch(0)
    assert len(list(s)) == 100


def test_iter_requires_set_epoch() -> None:
    with pytest.raises(ValueError, match="set_epoch"):
        list(ResumableSampler(10, seed=0))


@pytest.mark.parametrize("seed", [-1, 2**31])
def test_seed_bounds(seed: int) -> None:
    with pytest.raises(ValueError, match="seed"):
        ResumableSampler(10, seed=seed)


def test_start_index_bounds() -> None:
    s = ResumableSampler(10, seed=0)
    with pytest.raises(ValueError, match="start_index"):
        s.set_epoch(0, start_index=11)


def test_single_process_order_is_unchanged() -> None:
    s = ResumableSampler(12, seed=3)
    s.set_epoch(0)
    assert list(s) == [8, 0, 5, 9, 7, 4, 2, 10, 3, 1, 11, 6]


def _rank_streams(num_samples: int, world_size: int, *, start_index: int = 0) -> list[list[int]]:
    streams = []
    for rank in range(world_size):
        s = ResumableSampler(num_samples, seed=3, rank=rank, world_size=world_size)
        s.set_epoch(0, start_index=start_index)
        streams.append(list(s))
    return streams


def test_ranks_partition_the_epoch() -> None:
    streams = _rank_streams(12, 3)
    assert [len(s) for s in streams] == [4, 4, 4]
    assert sorted(i for s in streams for i in s) == list(range(12))


def test_ranks_drop_the_same_tail() -> None:
    full = _rank_streams(14, 1)[0]
    streams = _rank_streams(14, 4)
    assert [len(s) for s in streams] == [3, 3, 3, 3]
    assert sorted(i for s in streams for i in s) == sorted(full[:12])


@pytest.mark.parametrize("world_size, accum", [(1, 4), (2, 2), (4, 1)])
def test_step_sets_do_not_depend_on_world_size(world_size: int, accum: int) -> None:
    batch = 2
    per_rank, global_batch = accum * batch, world_size * accum * batch
    full = _rank_streams(64, 1)[0]
    streams = _rank_streams(64, world_size)
    for step in range(64 // global_batch):
        taken = {i for s in streams for i in s[step * per_rank:(step + 1) * per_rank]}
        assert taken == set(full[step * global_batch:(step + 1) * global_batch])


def test_global_start_index_resumes_every_rank() -> None:
    full = _rank_streams(24, 2)
    assert _rank_streams(24, 2, start_index=8) == [s[4:] for s in full]


def test_len_is_this_ranks_share() -> None:
    assert len(ResumableSampler(14, seed=0, rank=1, world_size=4)) == 3


@pytest.mark.parametrize("rank, world_size", [(2, 2), (-1, 2), (0, 0)])
def test_rank_bounds(rank: int, world_size: int) -> None:
    with pytest.raises(ValueError, match="rank|world_size"):
        ResumableSampler(10, seed=0, rank=rank, world_size=world_size)


def test_needs_a_sample_per_rank() -> None:
    with pytest.raises(ValueError, match="num_samples must be >= world_size"):
        ResumableSampler(3, seed=0, rank=0, world_size=4)


def test_start_index_must_be_a_multiple_of_world_size() -> None:
    s = ResumableSampler(10, seed=0, rank=0, world_size=2)
    with pytest.raises(ValueError, match="multiple of world_size"):
        s.set_epoch(0, start_index=3)

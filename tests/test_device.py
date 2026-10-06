import pytest
import torch

from common.device import resolve_device


def test_single_process_takes_the_named_device_as_is() -> None:
    assert resolve_device("cpu") == torch.device("cpu")
    assert resolve_device("cuda:1") == torch.device("cuda", 1)


def test_multi_process_cuda_uses_the_rank(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 8)
    assert resolve_device("cuda", rank=3, world_size=8) == torch.device("cuda", 3)


def test_multi_process_cpu_is_allowed() -> None:
    assert resolve_device("cpu", rank=1, world_size=2) == torch.device("cpu")


@pytest.mark.parametrize("name, message", [("cuda:1", "must not name a device index"), ("mps", "cuda or cpu")])
def test_multi_process_rejects_ambiguous_devices(name: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        resolve_device(name, world_size=2)


def test_world_size_cannot_exceed_visible_gpus(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 4)
    with pytest.raises(ValueError, match="world_size must be <= the number of visible GPUs, received: world_size=8, visible GPUs=4"):
        resolve_device("cuda", world_size=8)


@pytest.mark.parametrize("rank, world_size", [(2, 2), (-1, 2), (0, 0)])
def test_rank_bounds(rank: int, world_size: int) -> None:
    with pytest.raises(ValueError, match="0 <= rank < world_size must hold"):
        resolve_device("cpu", rank=rank, world_size=world_size)

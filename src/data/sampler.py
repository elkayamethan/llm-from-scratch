from collections.abc import Iterator

import torch

from torch.utils.data import Sampler


class ResumableSampler(Sampler[int]):
    """
    Sampler that depends only on 'epoch', 'seed', 'start_index' skips samples within-epoch.
    Rank r gets every world_size-th index of the permutation.

    Note: start_index counts samples consumed by all ranks together.
    Note: __len__ returns the rank's share of the total, and ignores 'start_index'.
    """

    def __init__(self, num_samples: int, *, seed: int, rank: int = 0, world_size: int = 1) -> None:
        super().__init__()

        if num_samples <= 0:
            raise ValueError(f"num_samples must be > 0, received: {num_samples}")
        if seed < 0 or seed >= 2**31:
            raise ValueError(f"0 <= seed < 2^31 must hold, received: {seed}")
        if world_size < 1:
            raise ValueError(f"world_size must be >= 1, received: {world_size}")
        if not (0 <= rank < world_size):
            raise ValueError(f"0 <= rank < world_size must hold, received: rank={rank}, world_size={world_size}")
        if num_samples < world_size:
            raise ValueError(f"num_samples must be >= world_size, received: num_samples={num_samples}, world_size={world_size}")

        self.num_samples = num_samples
        self.seed = seed
        self.rank = rank
        self.world_size = world_size
        self._epoch: int | None = None
        self._start_index = 0
        self._usable = num_samples - num_samples % world_size


    def set_epoch(self, epoch: int, *, start_index: int = 0) -> None:
        if 0 > epoch or epoch >= 2**32:
            raise ValueError(f"0 <= epoch < 2^32 must hold, received: {epoch}")
        if 0 > start_index or start_index > self._usable:
            raise ValueError(f"0 <= start_index <= {self._usable} must hold, received: {start_index}")
        if start_index % self.world_size != 0:
            raise ValueError(f"start_index must be a multiple of world_size, received: start_index={start_index}, world_size={self.world_size}")

        self._epoch = epoch
        self._start_index = start_index


    def __iter__(self) -> Iterator[int]:
        if self._epoch is None:
            raise ValueError("set_epoch must be called before iterating")
    
        generator = torch.Generator().manual_seed((self.seed << 32) | self._epoch)
        perm = torch.randperm(self.num_samples, generator=generator)
        return iter(perm[self._start_index + self.rank : self._usable : self.world_size].tolist())


    def __len__(self) -> int:
        return self.num_samples // self.world_size

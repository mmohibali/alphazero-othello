"""Fixed-capacity circular replay buffer with disk persistence (.npz)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Tuple

import numpy as np

from engine.othello import ACTION_SPACE_SIZE, BOARD_SIZE


@dataclass
class TrainingSample:
    """Single canonical training example produced by self-play."""

    board: np.ndarray       # shape (3, 8, 8), float32 (binary 0/1)
    legal_mask: np.ndarray  # shape (65,), float32 (binary 0/1)
    policy: np.ndarray      # shape (65,), float32 summing to 1.0
    value: float            # +1.0, -1.0, or 0.0 from active player's view


class ReplayBuffer:
    """Memory-efficient FIFO ring buffer storing self-play training samples.

    Boards and legal masks are stored as uint8 (4x smaller in RAM/disk) and
    cast to float32 on batch sampling.
    """

    def __init__(self, capacity: int = 50_000) -> None:
        if capacity <= 0:
            raise ValueError(f"Capacity must be positive, got {capacity}")
        self.capacity = capacity
        self.boards = np.zeros((capacity, 3, BOARD_SIZE, BOARD_SIZE), dtype=np.uint8)
        self.legal_masks = np.zeros((capacity, ACTION_SPACE_SIZE), dtype=np.uint8)
        self.policies = np.zeros((capacity, ACTION_SPACE_SIZE), dtype=np.float32)
        self.values = np.zeros((capacity,), dtype=np.float32)
        self._ptr: int = 0
        self._size: int = 0

    def __len__(self) -> int:
        return self._size

    def add_batch(
        self,
        boards: np.ndarray,
        legal_masks: np.ndarray,
        policies: np.ndarray,
        values: np.ndarray,
    ) -> None:
        """Append a batch of samples, overwriting oldest entries if full."""
        n = len(values)
        if n == 0:
            return

        boards_u8 = boards.astype(np.uint8, copy=False)
        masks_u8 = legal_masks.astype(np.uint8, copy=False)
        policies_f32 = policies.astype(np.float32, copy=False)
        values_f32 = values.astype(np.float32, copy=False)

        if n >= self.capacity:
            # Keep only the most recent `capacity` samples
            self.boards[:] = boards_u8[-self.capacity :]
            self.legal_masks[:] = masks_u8[-self.capacity :]
            self.policies[:] = policies_f32[-self.capacity :]
            self.values[:] = values_f32[-self.capacity :]
            self._ptr = 0
            self._size = self.capacity
            return

        end = self._ptr + n
        if end <= self.capacity:
            self.boards[self._ptr : end] = boards_u8
            self.legal_masks[self._ptr : end] = masks_u8
            self.policies[self._ptr : end] = policies_f32
            self.values[self._ptr : end] = values_f32
        else:
            first = self.capacity - self._ptr
            second = n - first
            self.boards[self._ptr :] = boards_u8[:first]
            self.legal_masks[self._ptr :] = masks_u8[:first]
            self.policies[self._ptr :] = policies_f32[:first]
            self.values[self._ptr :] = values_f32[:first]

            self.boards[:second] = boards_u8[first:]
            self.legal_masks[:second] = masks_u8[first:]
            self.policies[:second] = policies_f32[first:]
            self.values[:second] = values_f32[first:]

        self._ptr = end % self.capacity
        self._size = min(self.capacity, self._size + n)

    def sample(
        self, batch_size: int, rng: np.random.Generator
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Uniformly sample a mini-batch of `(boards, legal_masks, policies, values)`."""
        if self._size == 0:
            raise ValueError("Cannot sample from an empty ReplayBuffer.")
        replace = batch_size > self._size
        indices = rng.choice(self._size, size=batch_size, replace=replace)
        return (
            self.boards[indices].astype(np.float32),
            self.legal_masks[indices].astype(np.float32),
            self.policies[indices].copy(),
            self.values[indices].copy(),
        )

    def save(self, path: str | Path) -> None:
        """Persist populated buffer entries to a compressed `.npz` archive."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            capacity=np.array([self.capacity], dtype=np.int64),
            ptr=np.array([self._ptr], dtype=np.int64),
            size=np.array([self._size], dtype=np.int64),
            boards=self.boards[: self._size],
            legal_masks=self.legal_masks[: self._size],
            policies=self.policies[: self._size],
            values=self.values[: self._size],
        )

    @classmethod
    def load(cls, path: str | Path, capacity: int | None = None) -> ReplayBuffer:
        """Restore a ReplayBuffer from a `.npz` archive."""
        data = np.load(Path(path))
        saved_cap = int(data["capacity"][0])
        buf = cls(capacity=capacity if capacity is not None else saved_cap)
        size = int(data["size"][0])
        if size > 0:
            buf.add_batch(
                data["boards"][:size],
                data["legal_masks"][:size],
                data["policies"][:size],
                data["values"][:size],
            )
            if capacity is None or capacity == saved_cap:
                buf._ptr = int(data["ptr"][0]) % buf.capacity
        return buf
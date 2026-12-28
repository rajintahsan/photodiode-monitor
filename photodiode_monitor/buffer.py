"""Fixed-memory, thread-safe storage of the most recent samples."""

from __future__ import annotations

import threading

import numpy as np


class RingBuffer:
    """Keep the newest ``capacity`` rows, addressed by absolute row number.

    Row 0 is the first row ever appended. ``total`` counts every row appended,
    so indices keep their meaning after old rows have been overwritten.
    """

    def __init__(self, capacity: int, columns: int | None = None):
        if capacity < 1:
            raise ValueError("Capacity must be at least one row.")
        self.capacity = int(capacity)
        shape = self.capacity if columns is None else (self.capacity, columns)
        self._data = np.empty(shape, dtype=np.float64)
        self._total = 0
        self._lock = threading.Lock()

    @property
    def total(self) -> int:
        with self._lock:
            return self._total

    @property
    def oldest(self) -> int:
        with self._lock:
            return max(0, self._total - self.capacity)

    def append(self, rows) -> None:
        rows = np.asarray(rows, dtype=np.float64)
        with self._lock:
            kept = rows[-self.capacity:]
            position = (self._total + len(rows) - len(kept)) % self.capacity
            head = min(len(kept), self.capacity - position)
            self._data[position:position + head] = kept[:head]
            self._data[:len(kept) - head] = kept[head:]
            self._total += len(rows)

    def read(self, start: int, stop: int | None = None):
        """Return ``(first, copy)`` for the still-stored part of [start, stop)."""
        with self._lock:
            stop = self._total if stop is None else min(stop, self._total)
            start = max(start, 0, self._total - self.capacity)
            if stop <= start:
                return start, self._data[:0].copy()
            low, count = start % self.capacity, stop - start
            head = min(count, self.capacity - low)
            if head == count:
                return start, self._data[low:low + count].copy()
            return start, np.concatenate(
                (self._data[low:], self._data[:count - head]))

    def last(self, count: int):
        """Return ``(first, copy)`` of the newest ``count`` rows (or fewer)."""
        with self._lock:
            total = self._total
        return self.read(total - count, total)

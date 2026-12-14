"""Synchronize independent GPU experiments without aggregating models or metrics."""

import os
import time
from datetime import timedelta

from torch import distributed


class PairedClock:
    """One elapsed time for all ranks and identical draws within each adjacent pair."""

    def __init__(self) -> None:
        self.rank = int(os.environ["RANK"])
        self.count = int(os.environ["WORLD_SIZE"])
        if self.count not in (2, 4):
            raise ValueError("A pair of VAEs requires two or four ranks")
        store = distributed.TCPStore(
            os.environ["MASTER_ADDR"],
            int(os.environ["MASTER_PORT"]),
            None,
            False,
            timeout=timedelta(minutes=10),
        )
        self.store = distributed.PrefixStore("vae-" + os.environ["TORCHELASTIC_RUN_ID"], store)

    def exchange(self, key: str, started: float = 0.0, check: str = "") -> float:
        self.store.set(f"{key}/{self.rank}", check or "ok")
        if self.rank == 0:
            keys = [f"{key}/{index}" for index in range(self.count)]
            self.store.wait(keys)
            if check:
                values = self.store.multi_get(keys)
                if values[::2] != values[1::2]:
                    raise ValueError((key, values))
            self.store.set(f"{key}/time", str(time.monotonic() - started))
        return float(self.store.get(f"{key}/time"))

    def close(self) -> None:
        self.exchange("leaving")

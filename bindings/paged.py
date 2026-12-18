"""A small paged KV cache for one layer: a pool of fixed-size blocks, a free list, and a block table per sequence.
Sequences of different lengths only use the blocks they need, so memory is not reserved for the longest one."""
import torch
from .loader import load_paged


class PagedKVCache:
    def __init__(self, num_blocks, n_kv_heads, block_size=64, dtype=torch.float16, device="cuda"):
        self.bs, self.hkv, self.dtype, self.device = block_size, n_kv_heads, dtype, device
        shape = (num_blocks, n_kv_heads, block_size, 64)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.free = list(range(num_blocks - 1, -1, -1))      # pop() hands out block 0 first
        self.table = {}                                       # sequence id -> list of pool block ids
        self.length = {}                                      # sequence id -> tokens stored
        self._next = 0
        self._ext = None

    def new_sequence(self):
        sid = self._next; self._next += 1
        self.table[sid], self.length[sid] = [], 0
        return sid

    def append(self, sid, k_new, v_new):
        """k_new, v_new: [Hkv, n, 64] tokens appended to sequence `sid`."""
        n = k_new.shape[1]
        done = 0
        while done < n:
            pos = self.length[sid]
            if pos % self.bs == 0:                            # current block is full (or none yet)
                if not self.free:
                    raise MemoryError("paged KV cache is out of blocks")
                self.table[sid].append(self.free.pop())
            blk, off = self.table[sid][pos // self.bs], pos % self.bs
            take = min(n - done, self.bs - off)
            self.k[blk, :, off:off + take] = k_new[:, done:done + take]
            self.v[blk, :, off:off + take] = v_new[:, done:done + take]
            self.length[sid] += take
            done += take

    def free_sequence(self, sid):
        self.free.extend(reversed(self.table.pop(sid)))
        del self.length[sid]

    def tables(self, sids):
        maxb = max(1, max(len(self.table[s]) for s in sids))
        bt = torch.zeros(len(sids), maxb, dtype=torch.int32)
        for i, s in enumerate(sids):
            if self.table[s]:
                bt[i, :len(self.table[s])] = torch.tensor(self.table[s], dtype=torch.int32)
        lens = torch.tensor([self.length[s] for s in sids], dtype=torch.int32)
        return bt.to(self.device), lens.to(self.device)

    def decode(self, q, sids, chunk=512):
        """q: [B, H, 1, 64], one new query per sequence in `sids`."""
        if self._ext is None:
            self._ext = load_paged()
        bt, lens = self.tables(sids)
        return self._ext.decode_paged(q, self.k, self.v, bt, lens, chunk)

    def used_bytes(self):
        return sum(len(t) for t in self.table.values()) * self.hkv * self.bs * 64 * self.k.element_size() * 2

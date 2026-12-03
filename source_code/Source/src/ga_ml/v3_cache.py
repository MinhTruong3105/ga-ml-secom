from __future__ import annotations

import hashlib
import os
import pickle
import shutil
import tempfile
import time
from collections import OrderedDict
from collections.abc import MutableMapping
from pathlib import Path
from typing import Any, Iterator

from .v3_checkpoint import canonical_json


class CacheCorruptionError(RuntimeError):
    pass


class CacheCollisionError(RuntimeError):
    pass


class DiskBudget:
    """Shared cache-disk budget with a free-space safety reserve.

    The budget is shared by every cache layer and outer-fold partition in one
    experiment.  Cache writes are optional optimizations, so exceeding the
    budget skips persistence instead of turning a valid model evaluation into
    a failed chromosome.
    """

    def __init__(self, root: str | Path, max_disk_mb: float | None = None, min_free_disk_mb: float = 0):
        self.root = Path(root); self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = None if max_disk_mb is None else max(0, int(float(max_disk_mb) * 1024 * 1024))
        self.min_free_bytes = max(0, int(float(min_free_disk_mb) * 1024 * 1024))
        self.current_bytes = sum(p.stat().st_size for p in self.root.rglob("*.pkl"))
        self.write_skips = 0; self.skip_reasons: dict[str, int] = {}

    def allow(self, additional_bytes: int) -> tuple[bool, str]:
        additional = max(0, int(additional_bytes))
        if self.max_bytes is not None and self.current_bytes + additional > self.max_bytes:
            return False, "cache_disk_quota"
        free = shutil.disk_usage(self.root).free
        if free - additional < self.min_free_bytes:
            return False, "free_space_reserve"
        return True, ""

    def record_write(self, delta_bytes: int):
        self.current_bytes = max(0, self.current_bytes + int(delta_bytes))

    def record_skip(self, reason: str):
        self.write_skips += 1; self.skip_reasons[reason] = self.skip_reasons.get(reason, 0) + 1


class TieredCache(MutableMapping):
    """LRU memory cache with optional checksummed atomic disk persistence."""

    def __init__(self, root: str | Path, namespace: str, persistence: str = "memory", max_memory_mb: float = 512,
                 disk_budget: DiskBudget | None = None):
        if persistence not in {"memory", "disk", "hybrid"}: raise ValueError("persistence must be memory, disk, or hybrid")
        self.root = Path(root) / namespace; self.root.mkdir(parents=True, exist_ok=True)
        self.persistence = persistence; self.max_bytes = max(1, int(float(max_memory_mb) * 1024 * 1024))
        self.memory: OrderedDict[str, tuple[str, Any, int]] = OrderedDict(); self.current_memory_bytes = 0; self.peak_memory_bytes = 0
        self.hits = self.misses = self.writes = self.evictions = self.corruptions = 0
        self.disk_writes = self.disk_write_skips = 0; self.disk_skip_reasons: dict[str, int] = {}
        self.lookup_seconds = self.write_seconds = 0.0
        self.disk_budget = disk_budget

    @staticmethod
    def _identity(key) -> tuple[str, str]:
        key_repr = canonical_json(key); return hashlib.sha256(key_repr.encode()).hexdigest(), key_repr

    def _path(self, digest: str) -> Path: return self.root / digest[:2] / f"{digest}.pkl"

    def __getitem__(self, key):
        started=time.perf_counter(); digest,key_repr=self._identity(key)
        try:
            if digest in self.memory:
                stored_key,value,size=self.memory[digest]
                if stored_key != key_repr: raise CacheCollisionError(f"Memory key collision: {digest}")
                self.memory.move_to_end(digest); self.hits += 1; return value
            if self.persistence in {"disk","hybrid"}:
                path=self._path(digest)
                if path.exists():
                    try:
                        envelope=pickle.loads(path.read_bytes()); blob=envelope["value_blob"]
                        if envelope.get("key_repr") != key_repr: raise CacheCollisionError(f"Disk key collision: {digest}")
                        if hashlib.sha256(blob).hexdigest() != envelope.get("checksum"): raise CacheCorruptionError(f"Cache checksum mismatch: {path}")
                        value=pickle.loads(blob)
                    except (CacheCollisionError,CacheCorruptionError): self.corruptions += 1; raise
                    except Exception as exc: self.corruptions += 1; raise CacheCorruptionError(f"Unreadable cache entry {path}: {exc}") from exc
                    self.hits += 1
                    if self.persistence == "hybrid": self._put_memory(digest,key_repr,value)
                    return value
            self.misses += 1; raise KeyError(key)
        finally: self.lookup_seconds += time.perf_counter()-started

    def __setitem__(self,key,value):
        started=time.perf_counter(); digest,key_repr=self._identity(key)
        try:
            if self.persistence in {"memory","hybrid"}: self._put_memory(digest,key_repr,value)
            if self.persistence in {"disk","hybrid"}:
                blob=pickle.dumps(value,protocol=pickle.HIGHEST_PROTOCOL); envelope={"key_repr":key_repr,"checksum":hashlib.sha256(blob).hexdigest(),"value_blob":blob}
                target=self._path(digest); target.parent.mkdir(parents=True,exist_ok=True)
                existing_size=target.stat().st_size if target.exists() else 0
                if target.exists():
                    existing=pickle.loads(target.read_bytes())
                    if existing.get("key_repr") != key_repr: raise CacheCollisionError(f"Disk key collision: {digest}")
                payload=pickle.dumps(envelope,protocol=pickle.HIGHEST_PROTOCOL)
                allowed,reason=(True,"") if self.disk_budget is None else self.disk_budget.allow(len(payload)-existing_size)
                if not allowed:
                    # Even disk-only mode keeps a bounded in-memory fallback so
                    # a cache-capacity event never becomes a failed evaluation.
                    if self.persistence == "disk": self._put_memory(digest,key_repr,value)
                    self.disk_write_skips += 1; self.disk_skip_reasons[reason]=self.disk_skip_reasons.get(reason,0)+1
                    self.disk_budget.record_skip(reason)
                    self.writes += 1
                    return
                fd,temp_name=tempfile.mkstemp(prefix=".cache-",suffix=".tmp",dir=target.parent)
                try:
                    with os.fdopen(fd,"wb") as handle: handle.write(payload); handle.flush(); os.fsync(handle.fileno())
                    os.replace(temp_name,target)
                    self.disk_writes += 1
                    if self.disk_budget is not None: self.disk_budget.record_write(len(payload)-existing_size)
                finally:
                    if os.path.exists(temp_name): os.unlink(temp_name)
            self.writes += 1
        finally: self.write_seconds += time.perf_counter()-started

    def _put_memory(self,digest,key_repr,value):
        size=len(pickle.dumps(value,protocol=pickle.HIGHEST_PROTOCOL))+len(key_repr)
        if digest in self.memory: self.current_memory_bytes -= self.memory.pop(digest)[2]
        self.memory[digest]=(key_repr,value,size); self.current_memory_bytes += size; self.memory.move_to_end(digest)
        while self.current_memory_bytes > self.max_bytes and self.memory:
            _,(_,_,removed)=self.memory.popitem(last=False); self.current_memory_bytes -= removed; self.evictions += 1
        self.peak_memory_bytes=max(self.peak_memory_bytes,self.current_memory_bytes)

    def __delitem__(self,key):
        digest,_=self._identity(key)
        if digest in self.memory: self.current_memory_bytes -= self.memory.pop(digest)[2]
        path=self._path(digest)
        if path.exists():
            size=path.stat().st_size; path.unlink()
            if self.disk_budget is not None: self.disk_budget.record_write(-size)

    def __iter__(self)->Iterator:
        raise TypeError("TieredCache iteration is intentionally unsupported; use stats")

    def __len__(self): return len(self.memory) if self.persistence=="memory" else sum(1 for _ in self.root.rglob("*.pkl"))

    def __contains__(self,key):
        digest,key_repr=self._identity(key)
        if digest in self.memory:
            if self.memory[digest][0] != key_repr: raise CacheCollisionError(f"Memory key collision: {digest}")
            return True
        return self.persistence in {"disk","hybrid"} and self._path(digest).exists()

    @property
    def disk_bytes(self): return sum(p.stat().st_size for p in self.root.rglob("*.pkl"))

    def stats(self):
        return {"namespace":self.root.name,"persistence":self.persistence,"entries":len(self),"hits":self.hits,"misses":self.misses,"writes":self.writes,"disk_writes":self.disk_writes,"disk_write_skips":self.disk_write_skips,"disk_skip_reasons":canonical_json(self.disk_skip_reasons),"evictions":self.evictions,"corruptions":self.corruptions,"current_memory_mb":self.current_memory_bytes/1024**2,"peak_memory_mb":self.peak_memory_bytes/1024**2,"disk_size_mb":self.disk_bytes/1024**2,"lookup_seconds":self.lookup_seconds,"write_seconds":self.write_seconds}


class SharedV3Cache:
    def __init__(self, root, persistence="hybrid", max_memory_mb=1024, disk_budget: DiskBudget | None = None):
        per_layer=max(1,float(max_memory_mb)/3)
        self.fitness=TieredCache(root,"fitness",persistence,per_layer,disk_budget)
        self.preprocessing=TieredCache(root,"preprocessing",persistence,per_layer,disk_budget)
        self.prediction=TieredCache(root,"prediction",persistence,per_layer,disk_budget)

    def attach(self,evaluator):
        evaluator.fitness_cache=self.fitness; evaluator.preprocess_cache=self.preprocessing; evaluator.prediction_cache=self.prediction
        return evaluator

    def stats_frame(self):
        import pandas as pd
        return pd.DataFrame([self.fitness.stats(),self.preprocessing.stats(),self.prediction.stats()])

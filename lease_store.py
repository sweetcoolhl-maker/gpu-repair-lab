"""Local prototype. POSIX immutable source files, one cooperating manager per store."""

from contextlib import contextmanager
from dataclasses import dataclass
from itertools import count
from threading import RLock
import os
import shutil


def identity(path):
    st = path.stat()
    return st.st_dev, st.st_ino, st.st_size, st.st_mtime_ns


@dataclass
class Entry:
    files: dict
    reserved: int
    until: float
    readers: int = 0
    closing: bool = False


class Store:
    """Deadline controls new readers. Already acquired views survive until their last exit."""

    def __init__(self, root, limit):
        self.root = root
        self.limit = limit
        self.used = 0
        self.lock = RLock()
        self.ids = count(1)
        self.live = {}

    def grant(self, files, now, ttl, copy=False):
        """files maps immutable (generation, shard) keys to (path, expected identity)."""
        with self.lock:
            self.expire(now)
            if len({k[0] for k in files}) > 1:
                raise ValueError('mixed generations')
            size = sum(stamp[2] for _, stamp in files.values())
            if not files or self.used + size > self.limit or ttl <= 0:
                return None
            token = next(self.ids)
            path = self.root / str(token)
            path.mkdir(parents=True)
            view = {}
            try:
                for i, (key, (source, stamp)) in enumerate(files.items()):
                    dest = path / str(i)
                    if identity(source) != stamp:
                        raise OSError('stale snapshot')
                    if copy:
                        shutil.copyfile(source, dest)
                        if identity(source) != stamp or dest.stat().st_size != stamp[2]:
                            raise OSError('changed source')
                    else:
                        os.link(source, dest)
                        if identity(dest) != stamp:
                            raise OSError('source replaced before link')
                    view[key] = dest
            except OSError:
                shutil.rmtree(path)
                return None
            self.live[token] = Entry(view, size, now + ttl)
            self.used += size
            return token

    def close(self, token):
        with self.lock:
            entry = self.live.get(token)
            if entry is None:
                return
            entry.closing = True
            if entry.readers == 0:
                shutil.rmtree(self.root / str(token))
                self.used -= entry.reserved
                del self.live[token]

    def expire(self, now):
        with self.lock:
            for token in list(self.live):
                if now >= self.live[token].until:
                    self.close(token)

    @contextmanager
    def read(self, token, now):
        with self.lock:
            self.expire(now)
            entry = self.live.get(token)
            if entry and entry.closing:
                entry = None
            if entry:
                entry.readers += 1
        try:
            yield dict(entry.files) if entry else {}
        finally:
            if entry:
                with self.lock:
                    entry.readers -= 1
                    if entry.closing:
                        self.close(token)

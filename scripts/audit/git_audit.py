"""Audit: read the project's git history WITHOUT git (git is not installed on this PC). Read-only.
Walks the commit chain of refs/heads/main, prints commit dates, and checks whether each split file of the
FIRST commit is byte-identical to the file on disk today (and when splits/ last changed).
Supports loose objects and pack files (v2 index; OFS/REF delta).
  D:\\CV\\venv\\Scripts\\python.exe -I D:\\CV\\work\\audit\\scripts\\git_audit.py
"""
import datetime as dt
import hashlib
import json
import os
import struct
import sys
import zlib
from pathlib import Path

REPO = Path(os.environ.get("CSE437_CV", r"D:\CV")) / "cse437-p5-shelf-audit"   # was E:\CV until 2026-11-24
GIT = REPO / ".git"


class Packs:
    def __init__(self):
        self.packs = []
        for idx in (GIT / "objects" / "pack").glob("*.idx"):
            raw = idx.read_bytes()
            assert raw[:4] == b"\xfftOc"
            n = struct.unpack(">I", raw[8 + 255 * 4: 8 + 256 * 4])[0]
            shas = [raw[1032 + 20 * i: 1052 + 20 * i] for i in range(n)]
            off0 = 1032 + 20 * n + 4 * n
            offs = list(struct.unpack(f">{n}I", raw[off0: off0 + 4 * n]))
            big0 = off0 + 4 * n
            for i, o in enumerate(offs):
                if o & 0x80000000:
                    k = o & 0x7FFFFFFF
                    offs[i] = struct.unpack(">Q", raw[big0 + 8 * k: big0 + 8 * k + 8])[0]
            self.packs.append((idx.with_suffix(".pack").read_bytes(), dict(zip(shas, offs))))

    def _read_at(self, pack, off):
        b = pack[off]; typ = (b >> 4) & 7; size = b & 15; shift = 4; off += 1
        while b & 0x80:
            b = pack[off]; size |= (b & 0x7F) << shift; shift += 7; off += 1
        if typ == 6:  # OFS_DELTA
            b = pack[off]; base = b & 0x7F; off += 1
            while b & 0x80:
                b = pack[off]; base = ((base + 1) << 7) | (b & 0x7F); off += 1
            btyp, bdata = self._read_at(pack, off - 0 - 0 if False else None) if False else (None, None)
            btyp, bdata = self._obj_at(pack, self._cur - base)
            return btyp, _apply(bdata, zlib.decompressobj().decompress(pack[off:]))
        if typ == 7:  # REF_DELTA
            bsha = pack[off: off + 20]; off += 20
            btyp, bdata = self.get(bsha.hex())
            return btyp, _apply(bdata, zlib.decompressobj().decompress(pack[off:]))
        return {1: "commit", 2: "tree", 3: "blob", 4: "tag"}[typ], zlib.decompressobj().decompress(pack[off:])

    def _obj_at(self, pack, off):
        saved = getattr(self, "_cur", None); self._cur = off
        try:
            return self._read_at(pack, off)
        finally:
            self._cur = saved

    def get(self, sha):
        for pack, table in self.packs:
            off = table.get(bytes.fromhex(sha))
            if off is not None:
                return self._obj_at(pack, off)
        return None


def _varint(d, i):
    v = s = 0
    while True:
        b = d[i]; i += 1; v |= (b & 0x7F) << s; s += 7
        if not b & 0x80:
            return v, i


def _apply(base, delta):
    _, i = _varint(delta, 0); _, i = _varint(delta, i); out = bytearray()
    while i < len(delta):
        op = delta[i]; i += 1
        if op & 0x80:
            off = size = 0
            for k in range(4):
                if op & (1 << k): off |= delta[i] << (8 * k); i += 1
            for k in range(3):
                if op & (1 << (4 + k)): size |= delta[i] << (8 * k); i += 1
            out += base[off: off + (size or 0x10000)]
        else:
            out += delta[i: i + op]; i += op
    return bytes(out)


PACKS = Packs()


def obj(sha):
    p = GIT / "objects" / sha[:2] / sha[2:]
    if p.exists():
        raw = zlib.decompress(p.read_bytes()); head, body = raw.split(b"\0", 1)
        return head.split()[0].decode(), body
    r = PACKS.get(sha)
    if r is None:
        raise KeyError(sha)
    return r


def tree(sha):
    _, body = obj(sha); entries = {}; i = 0
    while i < len(body):
        sp = body.index(b" ", i); nul = body.index(b"\0", sp)
        entries[body[sp + 1: nul].decode()] = (body[i:sp].decode(), body[nul + 1: nul + 21].hex()); i = nul + 21
    return entries


def commit(sha):
    _, body = obj(sha); text = body.decode("utf-8", "replace"); head, msg = text.split("\n\n", 1)
    info = {"sha": sha, "parents": [], "message": msg.strip().splitlines()[0]}
    for line in head.splitlines():
        k, v = line.split(" ", 1)
        if k == "tree": info["tree"] = v
        elif k == "parent": info["parents"].append(v)
        elif k == "committer":
            parts = v.rsplit(" ", 2); info["committer_time"] = dt.datetime.fromtimestamp(int(parts[1]), dt.timezone(dt.timedelta(hours=int(parts[2][:3]), minutes=int(parts[2][0] + parts[2][3:])))).isoformat()
        elif k == "author":
            info["author"] = v.rsplit(" ", 2)[0]
    return info


def blob_sha(data: bytes) -> str:
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


head = (GIT / "HEAD").read_text().split()[-1]
sha = (GIT / head).read_text().strip()
chain = []
while sha:
    c = commit(sha); chain.append(c); sha = c["parents"][0] if c["parents"] else None
chain.reverse()
report = {"commits": [{k: c[k] for k in ("sha", "committer_time", "message")} for c in chain]}

first = chain[0]
splits_first = tree(tree(first["tree"])["splits"][1])
report["first_commit_splits"] = {}
for name, (_, bsha) in sorted(splits_first.items()):
    disk = REPO / "splits" / name
    data = disk.read_bytes() if disk.exists() else None
    same = data is not None and blob_sha(data) == bsha
    if not same and data is not None:  # git may store LF while the checkout has CRLF
        same = blob_sha(data.replace(b"\r\n", b"\n")) == bsha
    report["first_commit_splits"][name] = {"blob": bsha, "identical_to_disk": same}
report["first_commit_files"] = sorted(tree(first["tree"]).keys())

# when did splits/ change?
prev = None; changes = []
for c in chain:
    t = tree(c["tree"]).get("splits")
    if t and t[1] != prev:
        changes.append({"commit": c["sha"][:10], "time": c["committer_time"], "message": c["message"]}); prev = t[1]
report["splits_tree_changes"] = changes
# was tuned.yaml / results ever committed?
last = tree(chain[-1]["tree"])
report["last_commit_top_level"] = sorted(last)
report["last_commit_configs"] = sorted(tree(last["configs"][1])) if "configs" in last else None
report["last_commit_results"] = sorted(tree(last["results"][1])) if "results" in last else None
json.dump(report, sys.stdout, indent=1)

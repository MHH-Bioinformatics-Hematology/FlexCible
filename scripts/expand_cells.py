"""Acquire and prepare training cells from a manifest (ENCODE .hic or 4DN .mcool plus
fold-change bigWigs), on any host: paths come from environment variables.

The pipeline is that of scripts/encode_expand.py (the training cells of the manuscript):
  ENCODE MAPQ30 .hic -> hicxchange convert at 2, 5, 10 and 25 kb -> checks (hg38 chr1
  length, bin size) -> cooler balance --ignore-diags 2 --max-iters 500 -> scripts/oe_proper.py
  4DN .mcool (ICE weights stored) -> scripts/oe_proper.py on each stored resolution
  ChIP: one fold-change-over-control bigWig per mark into hg38_<label>/<MARK>.bigwig

Manifest (configs/expand/):
  cells_*.csv    label, source (encode|4dn), hic_accession, hic_url (4dn only), ...
  bigwigs_*.csv  label, mark, accession (ENCODE file)

Downloads run as N parallel HTTP range streams into one preallocated .part file (the
proxy caps a single stream at a few MB/s) and are checked against size and md5 before
the file is renamed; derived files are written under a temporary name and renamed when
complete, so a rerun resumes at the first missing output.

Environment
  FLEXCIBLE_HM      data root (outputs encode_hic/, crosscell_oe/, hg38_<label>/)
  FLEXCIBLE_BIN     bin folder of the conda env (cooler, python, hicxchange)
  FLEXCIBLE_CODE    repository root (scripts/oe_proper.py)
  FLEXCIBLE_STAGE   scratch folder for balance and O/E (node-local disk if possible)

    python scripts/expand_cells.py --cells configs/expand/cells_encode_v1.csv \
        --bigwigs configs/expand/bigwigs_encode_v1.csv --only bcell tcd8 [--streams 8]
    python scripts/expand_cells.py --cells ... --list        # labels, no work
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HM = Path(os.environ.get("FLEXCIBLE_HM", "/mnt/processed/wolffjoa/hic-multiome"))
BIN = Path(os.environ.get("FLEXCIBLE_BIN", str(Path.home() / "miniconda3/envs/hicdiff/bin")))
CODE = Path(os.environ.get("FLEXCIBLE_CODE", str(Path(__file__).resolve().parents[1])))
STAGE = Path(os.environ.get("FLEXCIBLE_STAGE", str(HM / "expand_stage")))
ENC = HM / "encode_hic"
OE = HM / "crosscell_oe"
CHR1 = 248956422
RES = [2000, 5000, 10000, 25000]
API = "https://www.encodeproject.org"
_lock = threading.Lock()


def log(msg):
    with _lock:
        print(time.strftime("%H:%M:%S"), msg, flush=True)


def sh(cmd, check=True):
    r = subprocess.run(["bash", "-o", "pipefail", "-c", cmd], capture_output=True, text=True)
    if check and r.returncode != 0:
        raise RuntimeError(f"FAILED ({r.returncode}): {cmd}\n{r.stderr[-3000:]}")
    return r


# --------------------------------------------------------------------------- metadata
def meta(acc):
    """ENCODE file record, cached on disk."""
    cache = ENC / "meta" / f"{acc}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    for i in range(10):
        try:
            req = urllib.request.Request(f"{API}/files/{acc}/?format=json&frame=object",
                                         headers={"Accept": "application/json"})
            with urllib.request.urlopen(req, timeout=60) as fh:
                d = json.load(fh)
            keep = {k: d.get(k) for k in ("accession", "md5sum", "file_size", "href", "assembly",
                                          "status", "output_type", "dataset", "file_format")}
            keep["url"] = API + d["href"]
            cache.parent.mkdir(parents=True, exist_ok=True)
            tmp = cache.with_suffix(".part")
            tmp.write_text(json.dumps(keep))
            tmp.rename(cache)
            return keep
        except Exception as e:                                   # noqa: BLE001
            log(f"[meta retry {i}] {acc}: {e}")
            time.sleep(20)
    raise RuntimeError(f"no metadata for {acc}")


def remote_size(url):
    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=60) as fh:
        return int(fh.headers["Content-Length"])


def md5(path, bs=1 << 24):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        while b := fh.read(bs):
            h.update(b)
    return h.hexdigest()


# --------------------------------------------------------------------------- download
def fetch_range(url, start, end, fd, tries=20):
    """One HTTP range into the file at its offset, retried; returns bytes written."""
    pos = start
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={pos}-{end}"})
            with urllib.request.urlopen(req, timeout=120) as fh:
                while pos <= end:
                    b = fh.read(1 << 22)
                    if not b:
                        break
                    os.pwrite(fd, b, pos)
                    pos += len(b)
            if pos == end + 1:
                return
        except Exception as e:                                   # noqa: BLE001
            log(f"[range retry {i}] {pos}-{end}: {e}")
            time.sleep(min(60, 5 * (i + 1)))
    raise RuntimeError(f"range {start}-{end} of {url} never completed")


def download(url, dest: Path, size: int, md5sum: str | None, streams: int):
    """Parallel range download into dest.part, size and md5 check, rename."""
    if dest.exists():
        return dest
    part = Path(str(dest) + ".part")
    done_marker = Path(str(dest) + ".ranges.json")
    chunk = max(1 << 26, (size + 4 * streams - 1) // (4 * streams))     # >= 64 MB per range
    ranges = [(s, min(s + chunk, size) - 1) for s in range(0, size, chunk)]
    finished = set(json.loads(done_marker.read_text())) if done_marker.exists() else set()
    if not part.exists():
        finished = set()
        with open(part, "wb") as fh:
            fh.truncate(size)
    fd = os.open(part, os.O_RDWR)
    try:
        todo = [r for i, r in enumerate(ranges) if i not in finished]
        log(f"[dl] {dest.name}: {size / 1e9:.2f} GB, {len(todo)}/{len(ranges)} ranges, {streams} streams")
        t0 = time.time()

        def work(ir):
            i, (s, e) = ir
            fetch_range(url, s, e, fd)
            with _lock:
                finished.add(i)
                done_marker.write_text(json.dumps(sorted(finished)))

        with ThreadPoolExecutor(streams) as ex:
            list(ex.map(work, [(i, r) for i, r in enumerate(ranges) if i not in finished]))
        dt = time.time() - t0
        log(f"[dl] {dest.name}: {len(todo) * chunk / 1e6 / max(dt, 1):.1f} MB/s over {dt / 60:.1f} min")
    finally:
        os.close(fd)
    if part.stat().st_size != size:
        raise RuntimeError(f"{dest}: size {part.stat().st_size} != {size}")
    if md5sum:
        got = md5(part)
        if got != md5sum:
            part.unlink()
            done_marker.unlink(missing_ok=True)
            raise RuntimeError(f"{dest}: md5 {got} != {md5sum} (file removed; rerun)")
        log(f"[dl ok] {dest.name} md5 {got}")
    part.rename(dest)
    done_marker.unlink(missing_ok=True)
    return dest


# --------------------------------------------------------------------------- cools
def cool_check(path: Path, res: int):
    import cooler
    c = cooler.Cooler(str(path))
    cs = c.chromsizes
    chr1 = int(cs.get("chr1", cs.get("1", -1)))
    if chr1 != CHR1:
        raise RuntimeError(f"{path}: chr1 length {chr1}, not hg38")
    if c.binsize != res:
        raise RuntimeError(f"{path}: binsize {c.binsize} != {res}")
    return c


def cool_stats(path: Path, res: int) -> dict:
    import numpy as np
    c = cool_check(path, res)
    px = c.pixels()
    n = c.info["nnz"]
    tot = 0.0
    for i in range(0, n, 25_000_000):
        tot += float(px[i:i + 25_000_000]["count"].values.astype(np.float64).sum())
    w = c.bins()[:]["weight"]
    return {"path": str(path), "binsize": res, "nnz": int(n), "contacts": tot,
            "ice_masked_frac": float(w.isna().mean())}


def build_encode(cell: dict, streams: int):
    label, acc = cell["label"], cell["hic_accession"]
    outs = {r: OE / f"{label}_proper_{r // 1000}kb.cool" for r in RES}
    stats = ENC / "stats" / f"{label}.json"
    if all(o.exists() for o in outs.values()) and stats.exists():
        log(f"[have] {label}")
        return
    m = meta(acc)
    if m.get("assembly") != "GRCh38":
        raise RuntimeError(f"{label}: {acc} assembly {m.get('assembly')}")
    hic = ENC / f"{acc}.hic"
    need_hic = any(not (ENC / f"{label}_{r // 1000}kb.cool").exists() for r in RES)
    if need_hic:
        download(m["url"], hic, m["file_size"], m["md5sum"], streams)
    st = {}
    for res in RES:
        bal = ENC / f"{label}_{res // 1000}kb.cool"
        if not bal.exists():
            raw = STAGE / f"{label}_{res // 1000}kb.raw.cool"
            loc = STAGE / f"{label}_{res // 1000}kb.cool"
            log(f"[hic2cool] {label} {res}")
            sh(f"rm -f '{raw}' && {BIN}/hicxchange convert -r {res} -p 0 -s '{hic}' '{raw}'")
            cool_check(raw, res)
            sh(f"rm -f '{loc}' && mv '{raw}' '{loc}'")
            log(f"[balance] {label} {res}")
            sh(f"{BIN}/cooler balance --force -p 8 --ignore-diags 2 --max-iters 500 '{loc}'")
            sh(f"cp '{loc}' '{bal}.copy' && mv '{bal}.copy' '{bal}'")
            loc.unlink()
        if res == max(RES):
            st = cool_stats(bal, res)
        o = outs[res]
        if not o.exists():
            tmp = STAGE / f"oe_{o.name}"
            log(f"[oe_proper] {label} {res}")
            sh(f"rm -f '{tmp}' && cd '{CODE}' && {BIN}/python scripts/oe_proper.py "
               f"--input '{bal}' --output '{tmp}' --binsize {res}")
            sh(f"cp '{tmp}' '{o}.copy' && mv '{o}.copy' '{o}'")
            tmp.unlink()
            log(f"[oe ok] {label} {res}")
    st.update({"label": label, "accession": acc, "experiment": cell.get("experiment"),
               "assay": cell.get("assay"), "encode_md5": m["md5sum"], "source": "encode"})
    stats.parent.mkdir(parents=True, exist_ok=True)
    stats.write_text(json.dumps(st, indent=1))
    log(f"[stats] {label}: {st['contacts'] / 1e6:.1f} M contacts, masked {100 * st['ice_masked_frac']:.1f}%")
    if hic.exists():
        hic.unlink()
        log(f"[rm] {hic.name}")
    log(f"[built] {label}")


def build_4dn(cell: dict, streams: int):
    """4DN mcool with stored ICE weights: oe_proper on every resolution of RES it holds."""
    label, url = cell["label"], cell["hic_url"]
    outs = {r: OE / f"{label}_proper_{r // 1000}kb.cool" for r in RES}
    stats = ENC / "stats" / f"{label}.json"
    if all(o.exists() for o in outs.values()) and stats.exists():
        log(f"[have] {label}")
        return
    mcool = ENC / f"{label}.mcool"
    size = int(cell.get("hic_size") or 0) or remote_size(url)
    download(url, mcool, size, cell.get("hic_md5") or None, streams)
    import cooler
    have = {int(p.split("/")[-1]) for p in cooler.fileops.list_coolers(str(mcool))
            if p.split("/")[-1].isdigit()}
    st = {}
    for res in RES:
        if res not in have:
            log(f"[skip] {label}: mcool has no {res} bp level")
            continue
        src = f"{mcool}::/resolutions/{res}"
        if res == max(r for r in RES if r in have):
            c = cooler.Cooler(src)
            st = {"nnz": int(c.info["nnz"]), "contacts": float(c.info.get("sum") or 0),
                  "ice_masked_frac": float(c.bins()[:]["weight"].isna().mean())}
        o = outs[res]
        if not o.exists():
            tmp = STAGE / f"oe_{o.name}"
            log(f"[oe_proper] {label} {res}")
            sh(f"rm -f '{tmp}' && cd '{CODE}' && {BIN}/python scripts/oe_proper.py "
               f"--input '{src}' --output '{tmp}' --binsize {res}")
            sh(f"cp '{tmp}' '{o}.copy' && mv '{o}.copy' '{o}'")
            tmp.unlink()
            log(f"[oe ok] {label} {res}")
    st.update({"label": label, "accession": cell.get("hic_accession"), "url": url, "source": "4dn"})
    stats.parent.mkdir(parents=True, exist_ok=True)
    stats.write_text(json.dumps(st, indent=1))
    log(f"[built] {label}")


# --------------------------------------------------------------------------- chip
def chip(label: str, picks: list[dict], streams: int):
    out = HM / f"hg38_{label}"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for p in picks:
        m = meta(p["accession"])
        if m.get("assembly") != "GRCh38" or m.get("status") != "released":
            raise RuntimeError(f"{label} {p['mark']}: {m}")
        rows.append({"mark": p["mark"], "accession": m["accession"], "md5sum": m["md5sum"],
                     "file_size": m["file_size"], "dataset": m["dataset"], "url": m["url"]})
    with open(out / "picks.csv.part", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out / "picks.csv.part").rename(out / "picks.csv")
    for r in rows:
        download(r["url"], out / f"{r['mark']}.bigwig", r["file_size"], r["md5sum"], max(2, streams // 2))
    log(f"[chip ok] {label}: {len(rows)} marks")


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cells", required=True, help="cells manifest csv")
    ap.add_argument("--bigwigs", help="bigwig picks csv (label, mark, accession)")
    ap.add_argument("--only", nargs="*", help="labels (default: all)")
    ap.add_argument("--no-chip", action="store_true")
    ap.add_argument("--no-hic", action="store_true")
    ap.add_argument("--streams", type=int, default=8, help="parallel range streams per file")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    cells = [c for c in csv.DictReader(open(a.cells)) if not a.only or c["label"] in a.only]
    picks = {}
    if a.bigwigs:
        for r in csv.DictReader(open(a.bigwigs)):
            picks.setdefault(r["label"], []).append(r)
    if a.list:
        for c in cells:
            print(c["label"], c["source"], c.get("hic_accession"), len(picks.get(c["label"], [])), "marks")
        return
    for d in (ENC, ENC / "stats", ENC / "meta", OE, STAGE):
        d.mkdir(parents=True, exist_ok=True)
    bad = 0
    for c in cells:
        lab = c["label"]
        try:
            if not a.no_chip and picks.get(lab):
                chip(lab, picks[lab], a.streams)
            if not a.no_hic:
                (build_4dn if c["source"] == "4dn" else build_encode)(c, a.streams)
        except Exception as e:                                   # keep the rest going
            bad += 1
            log(f"[ERROR] {lab}: {e}")
    log(f"finished, {bad} errors")
    print("EXPAND_DONE" if bad == 0 else "EXPAND_ERRORS", flush=True)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()

"""Set up a one-model training run on an expanded cell set (any host; paths from a data root).

Discovers every cell under <root> that has the four proper O/E maps
(crosscell_oe/<cell>_proper_{2,5,10,25}kb.cool) and a track folder (hg38_<cell>/), takes
the sample settings of the released run from configs/expand/template_<k>kb.yaml (13 marks +
Meth, cohesin fraction row, depletion augmentation, reference dropout, continuous bin-size
embedding) and writes, under <root>/runs/expand/<name>/:

  cells.json                 the cells, their marks, assay and sources
  oe/                        the leave-one-out consensus maps of this cell set
  <name>_<k>kb.yaml          one config per bin size (samples, paths, caches, output dirs)
  consensus.sh               consensus_loo.py per bin size (run before precompute)
  precompute.sh              flexcible precompute per bin size
  stage.sh / train.sh / views.sh

missing_tracks of a sample are the tracks without a bigWig in its folder (Meth counts as
present when <root>/meth/<cell>/ exists; the template's extra_bigwig_dirs convention). The
hct116_auxin sample of the template is kept when its maps and tracks are present.

    python scripts/expand_train_setup.py --root /project/ag-heidel/wolffjoa/flexcible_hpc/data/hic-multiome \
        --name allmax_v1 [--exclude jurkat ...] [--heldout-chroms chr2 chr3 chr11 chr14 chr17] [--min-marks 1]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path

import yaml

CODE = Path(__file__).resolve().parents[1]
RES = [2000, 5000, 10000, 25000]
TRACKS13 = ["CTCF", "RAD21", "SMC3", "H3K27ac", "H3K27me3", "H3K36me3", "H3K4me1", "H3K4me2",
            "H3K4me3", "H3K79me2", "H3K9ac", "H3K9me3", "H4K20me1"]
# template sample name -> track folder name under <root> (the released run's conventions)
TEMPLATE_TRACKS = {"hct116": "perturb_chip/untreated", "hct116_auxin": "perturb_chip/auxin6h"}


def k(res):
    return f"{res // 1000}kb"


def marks_in(folder: Path):
    return sorted(p.stem for p in folder.glob("*.bigwig") if p.stem in TRACKS13) if folder.is_dir() else []


def assay_of(root: Path, cell: str, template_assay: str | None):
    if template_assay:
        return template_assay
    st = root / "encode_hic" / "stats" / f"{cell}.json"
    if st.exists():
        a = (json.loads(st.read_text()).get("assay") or "").lower()
        if "intact" in a:
            return "intact"
        if "micro" in a:
            return "microc"
    return "hic"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--exclude", nargs="*", default=[])
    ap.add_argument("--heldout-chroms", nargs="*", default=[],
                    help="chromosomes left out of every cell (data.chroms = the rest)")
    ap.add_argument("--min-marks", type=int, default=1)
    ap.add_argument("--code", default=str(CODE), help="repository root on the training host")
    ap.add_argument("--bin", default=os.environ.get("FLEXCIBLE_BIN", ""), help="conda env bin on the training host")
    ap.add_argument("--gpus", type=int, default=2)
    a = ap.parse_args()
    root = Path(a.root)
    run = root / "runs" / "expand" / a.name
    oe_dir = run / "oe"
    oe_dir.mkdir(parents=True, exist_ok=True)
    src_oe = root / "crosscell_oe"
    py = f"{a.bin}/python" if a.bin else "python"

    templates = {r: yaml.safe_load(open(CODE / "configs" / "expand" / f"template_{k(r)}.yaml")) for r in RES}
    t_samples = {s["name"]: s for s in templates[10000]["data"]["samples"]}

    # ---- cells: template cells first (their settings kept), then every other cell with maps + tracks
    cells = {}
    for name, s in t_samples.items():
        if name in a.exclude:
            continue
        if name == "hct116_auxin":
            maps = {r: root / "runs/perturb_validate/oe" / f"rad21_treated_proper_{k(r)}.cool" for r in RES}
        else:
            maps = {r: src_oe / f"{name}_proper_{k(r)}.cool" for r in RES}
        tracks = root / TEMPLATE_TRACKS.get(name, f"hg38_{name}")
        if not all(m.exists() for m in maps.values()) or not tracks.is_dir():
            print(f"template cell {name}: maps or tracks missing under {root}, skipped")
            continue
        cells[name] = dict(maps={r: str(m) for r, m in maps.items()}, tracks=str(tracks), template=True,
                           missing=list(s.get("missing_tracks", [])), assay=s.get("assay", "hic"),
                           meth=(root / "meth" / name).is_dir(), extra=dict(
                               (kk, s[kk]) for kk in ("train_chroms", "cohesin_fraction", "norm_like") if kk in s))
    for p in sorted(src_oe.glob("*_proper_2kb.cool")):
        name = p.name[: -len("_proper_2kb.cool")]
        if name in cells or name in a.exclude or name.startswith("consensus"):
            continue
        maps = {r: src_oe / f"{name}_proper_{k(r)}.cool" for r in RES}
        tracks = root / f"hg38_{name}"
        marks = marks_in(tracks)
        if not all(m.exists() for m in maps.values()) or len(marks) < a.min_marks:
            print(f"{name}: incomplete maps or {len(marks)} marks, skipped")
            continue
        meth = (root / "meth" / name).is_dir()
        missing = [t for t in TRACKS13 if t not in marks] + ([] if meth else ["Meth"])
        cells[name] = dict(maps={r: str(m) for r, m in maps.items()}, tracks=str(tracks), template=False,
                           missing=missing, assay=assay_of(root, name, None), meth=meth, extra={})
    consensus_cells = [c for c in cells if c != "hct116_auxin"]
    print(f"{len(cells)} samples ({len(consensus_cells)} in the consensus): {' '.join(cells)}")
    (run / "cells.json").write_text(json.dumps(cells, indent=1))

    # ---- configs
    def loo(name, r):
        base = "hct116" if name == "hct116_auxin" else name
        return str(oe_dir / f"consensus_loo_{base}_proper_{k(r)}.cool")

    all_chroms = [f"chr{i}" for i in range(1, 23)] + ["chrX"]
    for r in RES:
        cfg = copy.deepcopy(templates[r])
        d = cfg["data"]
        d["samples"] = []
        for name, c in cells.items():
            s = {"name": name, "cool_path": c["maps"][r], "bigwig_dir": c["tracks"],
                 "missing_tracks": c["missing"], "assay": c["assay"], "reference_cool": loo(name, r)}
            if c["meth"]:
                s["extra_bigwig_dirs"] = [str(root / "meth" / ("hct116" if name == "hct116_auxin" else name))]
            s.update(c["extra"])
            d["samples"].append(s)
        d["holdout_bed"] = str(root / "akita_holdout_valid_test.bed")
        d["train_regions_bed"] = str(root / "akita" / "akita_train_regions.bed")
        if a.heldout_chroms:
            d["chroms"] = [c for c in all_chroms if c not in a.heldout_chroms]
        cfg["sequence"]["fasta"] = str(root / "genome" / "hg38.fa")
        cfg["sequence"]["cache_dir"] = str(root / "genome_cache")
        cfg["motifs"]["dir"] = str(root / "motifs")
        tr = cfg["train"]
        tr["output_dir"] = str(run / f"{a.name}_{k(r)}")
        tr["cache_dir"] = str(root / "cache_expanded" / f"{a.name}_{k(r)}")
        tr["cohesin_aug_operator"] = str(root / "cohesin_fix" / f"operator_{k(r)}.pt")
        (run / f"{a.name}_{k(r)}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    # ---- shell steps
    cfgs = " ".join(str(run / f"{a.name}_{k(r)}.yaml") for r in RES)
    (run / "consensus.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\ncd " + a.code + "\n" + "".join(
        f"{py} scripts/consensus_loo.py --res {r} --dir {src_oe} --out-dir {oe_dir} --cells {' '.join(consensus_cells)} "
        f"--tmp {run}/consensus_tmp_{k(r)} &\n" for r in RES) + "wait\necho CONSENSUS_DONE\n")
    (run / "precompute.sh").write_text("#!/usr/bin/env bash\nset -euo pipefail\ncd " + a.code + "\n" + "".join(
        f"{py} -m flexcible.precompute --config {run}/{a.name}_{k(r)}.yaml --workers ${{WORKERS:-8}} "
        f"> {run}/precompute_{k(r)}.log 2>&1 &\n" for r in RES) + "wait\necho PRECOMPUTE_DONE\n")
    (run / "stage.sh").write_text(f"#!/usr/bin/env bash\nset -euo pipefail\ncd {a.code}\n"
                                  f"{py} -m flexcible.train_multires --configs {cfgs} --out {run}/model "
                                  f"--stage-dir {run}/stage --stage-only\necho STAGE_DONE\n")
    (run / "train.sh").write_text(f"#!/usr/bin/env bash\nset -euo pipefail\ncd {a.code}\n"
                                  f"export OMP_NUM_THREADS=${{OMP_NUM_THREADS:-8}}\n"
                                  f"{py} -m torch.distributed.run --standalone --nproc_per_node={a.gpus} "
                                  f"-m flexcible.train_multires --configs {cfgs} --out {run}/model "
                                  f"--stage-dir {run}/stage --resume\necho TRAIN_DONE\n")
    views = ", ".join(f"{r}: '{run}/{a.name}_{k(r)}'" for r in RES)
    (run / "views.sh").write_text(f"#!/usr/bin/env bash\nset -euo pipefail\ncd {a.code}\n{py} -c \"from pathlib import Path; "
                                  f"from flexcible.train_multires import write_views; "
                                  f"write_views(Path('{run}/model'), {{{views}}})\"\necho VIEWS_DONE\n")
    for sh in ("consensus.sh", "precompute.sh", "stage.sh", "train.sh", "views.sh"):
        (run / sh).chmod(0o755)
    print(f"written: {run}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Download the real material: BEELINE data + reference networks, Geneformer and scGPT weights, MGI orthologs.

Works on Linux (Colab), macOS and Windows.  Only the files that are needed are fetched (a ``git clone`` of the
Geneformer HuggingFace repository would pull several GB of other models).

    python scripts/download_real_data.py --out external                 # everything (~ 0.8 GB)
    python scripts/download_real_data.py --out external --what beeline  # only the BEELINE archives

Resulting layout
    external/BEELINE/            BEELINE-data.zip (262 MB) + BEELINE-Networks.zip (17 MB), unpacked  (Zenodo 3701939)
    external/models/Geneformer/  Geneformer-V1-10M/ (41 MB) + geneformer/gene_dictionaries_30m/*.pkl   (HuggingFace)
                                 [--geneformer V2-104M: Geneformer-V2-104M/ (418 MB) + geneformer/*_gc104M.pkl]
    external/models/scGPT_human/ args.json, vocab.json, best_model.pt  ("whole-human", Google Drive via gdown)
    external/HOM_MouseHumanSequence.rpt   mouse<->human homology (MGI, 15 MB) for the mouse data sets
"""
import argparse
import hashlib
import json
import os
import sys
import urllib.request
import zipfile

ZENODO_RECORD = "3701939"
HF_REPO = "ctheodoris/Geneformer"
GENEFORMER_FILES = {
    "V1-10M": ["Geneformer-V1-10M/config.json", "Geneformer-V1-10M/model.safetensors"]
              + [f"geneformer/gene_dictionaries_30m/{f}_gc30M.pkl"
                 for f in ("token_dictionary", "gene_median_dictionary", "gene_name_id_dict", "ensembl_mapping_dict")],
    "V2-104M": ["Geneformer-V2-104M/config.json", "Geneformer-V2-104M/model.safetensors"]
               + [f"geneformer/{f}_gc104M.pkl"
                  for f in ("token_dictionary", "gene_median_dictionary", "gene_name_id_dict", "ensembl_mapping_dict")],
}
SCGPT_WHOLE_HUMAN_FOLDER = "1oWh_-ZRdhtoGQ2Fw24HP41FgLoomVo-y"   # github.com/bowang-lab/scGPT#pretrained-scgpt-model-zoo
MGI_URL = "https://www.informatics.jax.org/downloads/reports/HOM_MouseHumanSequence.rpt"


def fetch(url: str, dest: str, md5: str | None = None):
    if os.path.exists(dest) and (md5 is None or _md5(dest) == md5):
        print(f"  ok (cached) {dest}")
        return dest
    tmp = dest + ".part"
    req = urllib.request.Request(url, headers={"User-Agent": "grnfm-downloader"})
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as fh:
        total, done = int(r.headers.get("Content-Length") or 0), 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            fh.write(chunk)
            done += len(chunk)
            if total:
                print(f"\r  {os.path.basename(dest)}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    if md5 and _md5(tmp) != md5:
        os.remove(tmp)
        raise RuntimeError(f"checksum mismatch for {url}")
    os.replace(tmp, dest)
    return dest


def _md5(path: str) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def safe_unzip(path: str, dest: str):
    """Extract without letting archive members escape ``dest``."""
    root = os.path.realpath(dest)
    with zipfile.ZipFile(path) as zf:
        for m in zf.infolist():
            target = os.path.realpath(os.path.join(root, m.filename))
            if target != root and not target.startswith(root + os.sep):
                raise RuntimeError(f"unsafe path in {path}: {m.filename}")
        zf.extractall(root)


def beeline(out: str):
    d = os.path.join(out, "BEELINE")
    os.makedirs(d, exist_ok=True)
    rec = json.load(urllib.request.urlopen(f"https://zenodo.org/api/records/{ZENODO_RECORD}"))
    for f in rec["files"]:
        md5 = f["checksum"].split(":", 1)[1] if f.get("checksum", "").startswith("md5:") else None
        z = fetch(f["links"]["self"], os.path.join(d, f["key"]), md5)
        marker = z + ".extracted"
        if not os.path.exists(marker):
            safe_unzip(z, d)
            open(marker, "w").close()
    print(f"  BEELINE -> {d}")


def geneformer(out: str, version: str):
    from huggingface_hub import hf_hub_download
    d = os.path.join(out, "models", "Geneformer")
    for f in GENEFORMER_FILES[version]:
        hf_hub_download(HF_REPO, f, local_dir=d)
        print(f"  ok {f}")
    print(f"  Geneformer {version} -> {d}")


def scgpt(out: str):
    try:
        import gdown
    except ImportError:
        sys.exit("pip install gdown   (scGPT weights are on Google Drive)")
    d = os.path.join(out, "models", "scGPT_human")
    need = ("args.json", "vocab.json", "best_model.pt")
    if not all(os.path.exists(os.path.join(d, f)) for f in need):
        gdown.download_folder(id=SCGPT_WHOLE_HUMAN_FOLDER, output=d, quiet=False)
    miss = [f for f in need if not os.path.exists(os.path.join(d, f))]
    if miss:
        sys.exit(f"scGPT download incomplete, missing {miss} in {d} (Google Drive quota? retry later or download the "
                 f"folder https://drive.google.com/drive/folders/{SCGPT_WHOLE_HUMAN_FOLDER} by hand)")
    print(f"  scGPT whole-human -> {d}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="external")
    ap.add_argument("--what", nargs="+", default=["beeline", "geneformer", "scgpt", "orthologs"],
                    choices=["beeline", "geneformer", "scgpt", "orthologs"])
    ap.add_argument("--geneformer", default="V1-10M", choices=list(GENEFORMER_FILES))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    if "beeline" in a.what:
        print("== BEELINE experimental data + reference networks (Zenodo)")
        beeline(a.out)
    if "geneformer" in a.what:
        print(f"== Geneformer {a.geneformer} (HuggingFace, selected files only)")
        geneformer(a.out, a.geneformer)
    if "scgpt" in a.what:
        print("== scGPT whole-human (Google Drive)")
        scgpt(a.out)
    if "orthologs" in a.what:
        print("== MGI mouse/human homology report")
        fetch(MGI_URL, os.path.join(a.out, "HOM_MouseHumanSequence.rpt"))
    dicts = "geneformer/gene_dictionaries_30m" if a.geneformer == "V1-10M" else "geneformer"
    print(f"\nnext:\n  python scripts/run_official_fm.py --beeline-root {a.out}/BEELINE --dataset hESC --network ChIP-seq \\\n"
          f"     --scgpt-dir {a.out}/models/scGPT_human --geneformer-dir {a.out}/models/Geneformer/Geneformer-{a.geneformer} \\\n"
          f"     --gf-dict-dir {a.out}/models/Geneformer/{dicts} --random-init-control")


if __name__ == "__main__":
    main()

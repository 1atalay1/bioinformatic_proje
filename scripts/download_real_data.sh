#!/usr/bin/env bash
# Downloads everything that could NOT be fetched inside the offline sandbox in which this project was built.
# Run it on a machine with normal internet access.  (Hosts that were blocked there: zenodo.org, huggingface.co, drive.google.com.)
set -euo pipefail
OUT="${1:-external}"
mkdir -p "$OUT" && cd "$OUT"

echo "== 1. Real BEELINE experimental data sets + reference networks (Zenodo record 3701939, ~ 1 GB)"
# hESC, hHep, mDC, mESC, mHSC-E/GM/L expression + ChIP-seq / STRING / non-specific ChIP-seq / LOF-GOF reference networks
curl -L -o BEELINE-data.zip   "https://zenodo.org/records/3701939/files/BEELINE-data.zip"
curl -L -o BEELINE-Networks.zip "https://zenodo.org/records/3701939/files/BEELINE-Networks.zip"
unzip -q BEELINE-data.zip && unzip -q BEELINE-Networks.zip
# the loader (grnfm.data.datasets.load_beeline_real) expects  <root>/inputs/scRNA-Seq/<set>/  and  <root>/inputs/Networks/{human,mouse}/
echo "   -> arrange as described in the docstring of load_beeline_real() if the archive layout differs"

echo "== 2. Geneformer weights + dictionaries (HuggingFace: ctheodoris/Geneformer)"
git lfs install
git clone https://huggingface.co/ctheodoris/Geneformer
echo "   model dir  : Geneformer/Geneformer-V1-10M   (or another released variant)"
echo "   dictionaries: Geneformer/geneformer/gene_dictionaries_30m/{token_dictionary_gc30M,gene_median_dictionary_gc30M,gene_name_id_dict_gc30M}.pkl"

echo "== 3. scGPT weights (Google Drive links are listed in https://github.com/bowang-lab/scGPT#pretrained-scgpt-model-zoo)"
echo "   download 'whole-human' (or 'brain', 'blood', ...) and unpack it to a directory containing args.json, vocab.json, best_model.pt"
echo
echo "Then run e.g.:"
echo "  python scripts/run_official_fm.py --beeline-root $PWD --dataset hESC --network ChIP-seq --scgpt-dir <scGPT_human dir> \\"
echo "     --geneformer-dir Geneformer/Geneformer-V1-10M --gf-token-dict <...token_dictionary...pkl> --gf-median-dict <...median...pkl> --gf-name-id-dict <...name_id...pkl>"

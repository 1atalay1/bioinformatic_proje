"""Mouse -> human gene symbol mapping for the human-trained foundation models (scGPT whole-human, Geneformer).

Five of the seven real BEELINE data sets are mouse (mDC, mESC, mHSC-E/GM/L).  The released scGPT / Geneformer
vocabularies are human (HGNC symbols / ENSG ids).  Upper-casing (``Sox2`` -> ``SOX2``) already matches most 1:1
orthologs; a table fixes the rest (e.g. ``Trp53`` -> ``TP53``).

Supported files
    * MGI's homology report ``HOM_MouseHumanSequence.rpt`` (tab separated, ~15 MB):
      https://www.informatics.jax.org/downloads/reports/HOM_MouseHumanSequence.rpt   -> only 1:1 homology classes
    * any 2-column CSV/TSV with a header: mouse symbol, human symbol
"""
from __future__ import annotations

import pandas as pd

MGI_HOMOLOGY_URL = "https://www.informatics.jax.org/downloads/reports/HOM_MouseHumanSequence.rpt"


class OrthologMap(dict):
    """{mouse symbol: human symbol} whose ``get`` also matches a symbol written in another case (a data set may spell
    mouse genes ``TRP53`` where MGI writes ``Trp53``); the exact spelling wins."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._upper = {}
        for k, v in self.items():
            self._upper.setdefault(str(k).upper(), v)

    def get(self, key, default=None):
        if key in self:
            return self[key]
        return self._upper.get(str(key).upper(), default)


def load_ortholog_map(path: str | None) -> dict[str, str]:
    """{mouse symbol: human symbol} (an :class:`OrthologMap`); ``None`` -> {}."""
    if not path:
        return {}
    with open(path) as fh:
        head = fh.readline()
    if "DB Class Key" in head:
        df = pd.read_csv(path, sep="\t", dtype=str)
        org = df["Common Organism Name"].str.lower()
        mouse = df[org.str.startswith("mouse")].groupby("DB Class Key")["Symbol"].agg(list)
        human = df[org == "human"].groupby("DB Class Key")["Symbol"].agg(list)
        out = {}
        for key in mouse.index.intersection(human.index):
            if len(mouse[key]) == 1 and len(human[key]) == 1:
                out[mouse[key][0]] = human[key][0]
        return OrthologMap(out)
    df = pd.read_csv(path, sep="\t" if "\t" in head else ",", dtype=str).dropna()
    return OrthologMap(zip(df.iloc[:, 0], df.iloc[:, 1]))

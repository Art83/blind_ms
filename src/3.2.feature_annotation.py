"""
Gene-level complex membership from CORUM, computed from the raw download.
"""
import pandas as pd
from config import DATA_DIR, TAB_DIR
from utils import symbol_to_ensg
from utils_features import corum

CORUM = DATA_DIR / "corum_human_complexes.txt"

gd = pd.read_csv(TAB_DIR / "gene_dict.tsv", sep="\t", dtype=str)
sym2ensg = symbol_to_ensg(gd, tag="annotation")

feats = corum(sym2ensg, CORUM)
if feats is None:
    raise SystemExit("CORUM input not found under data/")
# absence matters here: a gene without a CORUM entry is not in a complex
for c in ("is_in_complex", "n_complexes", "in_large_complex"):
    if c in feats.columns:
        feats[c] = feats[c].fillna(0)
feats.to_csv(TAB_DIR / "features_annotation.tsv", sep="\t", index=False)
print(f"features_annotation: {len(feats):,} genes, {feats.shape[1] - 1} columns")

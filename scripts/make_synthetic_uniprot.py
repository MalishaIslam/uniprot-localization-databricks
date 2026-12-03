"""Write a synthetic file in the exact UniProt REST TSV format, for local smoke tests.

The sequences are random but carry crude, class-specific targeting signals
(signal peptides, transit peptides, PTS1, KDEL, TM helices, NLS) and the
location comments mimic real UniProt text (evidence codes, notes, isoforms,
multi-location entries, non-standard residues, duplicates). Metrics on this
file only show that the pipeline runs; they say nothing about real proteins.

    python scripts/make_synthetic_uniprot.py data/synthetic_uniprot.tsv.gz --n 40000
"""

import argparse
import gzip
import os

import numpy as np

AA = list("ACDEFGHIKLMNPQRSTVWY")
# Approximate UniProt background frequencies
BG = np.array([8.3, 1.4, 5.5, 6.8, 3.9, 7.1, 2.3, 5.9, 5.8, 9.7, 2.4, 4.1, 4.7, 3.9, 5.5, 6.6, 5.3, 6.9, 1.1, 2.9])
BG = BG / BG.sum()
HYD = list("LLLLAAVVIIFFMC")

CLASSES = {  # name: (relative frequency, UniProt location text)
    "nucleus": (0.22, "Nucleus"),
    "cytoplasm": (0.20, "Cytoplasm"),
    "secreted": (0.16, "Secreted"),
    "cell_membrane": (0.12, "Cell membrane; Multi-pass membrane protein"),
    "mitochondrion": (0.10, "Mitochondrion matrix"),
    "endoplasmic_reticulum": (0.06, "Endoplasmic reticulum lumen"),
    "golgi": (0.04, "Golgi apparatus membrane; Single-pass type II membrane protein"),
    "plastid": (0.04, "Plastid, chloroplast stroma"),
    "lysosome_vacuole": (0.03, "Lysosome lumen"),
    "peroxisome": (0.02, "Peroxisome matrix"),
    "rare_compartment": (0.01, "Peroxisome membrane. Mitochondrion outer membrane"),  # multi -> dropped
}


def rnd(rng, n, alphabet=None, p=None):
    return "".join(rng.choice(alphabet or AA, n, p=p if alphabet is None else None))


def make_seq(rng, cls):
    L = int(np.clip(rng.lognormal(6.0, 0.5), 60, 1800))
    body = rnd(rng, L, p=BG)
    signal = lambda: "M" + rnd(rng, 3, list("KR")) + rnd(rng, 12, HYD) + rnd(rng, 6, list("AGSTL"))  # noqa: E731
    tm = lambda: rnd(rng, 20, HYD)  # noqa: E731
    if rng.random() < 0.25:  # 25 % of proteins carry no clear signal (realistic noise)
        return "M" + body
    if cls in ("secreted", "lysosome_vacuole"):
        s = signal() + body
    elif cls == "endoplasmic_reticulum":
        s = signal() + body + ("KDEL" if rng.random() < 0.6 else "")
    elif cls == "mitochondrion":
        s = "M" + "".join(rng.choice(list("RRLLSSAAKG"), 25)) + body
    elif cls == "plastid":
        s = "M" + "".join(rng.choice(list("SSSTTAAPVR"), 40)) + body
    elif cls == "peroxisome":
        s = "M" + body + ("SKL" if rng.random() < 0.7 else "")
    elif cls == "cell_membrane":
        parts = [body[i::5] for i in range(5)]
        s = "M" + "".join(p + tm() for p in parts[: rng.integers(1, 6)])
    elif cls == "golgi":
        s = "M" + rnd(rng, 10, p=BG) + tm() + body
    elif cls == "nucleus":
        s = "M" + body[: L // 2] + "PKKKRKV" + body[L // 2:]
    else:
        s = "M" + body
    return s


def location_text(rng, cls):
    loc = CLASSES[cls][1]
    eco = f"{{ECO:0000269|PubMed:{rng.integers(10**7, 4 * 10**7)}}}"
    terms = [f"{t.strip()} {eco}" for t in loc.replace(". ", ";").split(";")]
    text = "SUBCELLULAR LOCATION: " + "; ".join(terms) + "."
    r = rng.random()
    if r < 0.10:
        text += " Note=Translocates to the nucleus upon stimulation."
    elif r < 0.15:
        text = text.replace("SUBCELLULAR LOCATION: ", "SUBCELLULAR LOCATION: [Isoform 1]: ") + \
            " [Isoform 2]: Cytoplasm {ECO:0000305}."
    elif r < 0.25 and cls not in ("cytoplasm",):
        text += f" Cytoplasm {eco}."  # genuinely multi-location -> dropped by cleaning
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--n", type=int, default=40_000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)
    names = list(CLASSES)
    probs = np.array([CLASSES[c][0] for c in names])
    probs /= probs.sum()
    orgs = ["Homo sapiens (Human)", "Mus musculus (Mouse)", "Saccharomyces cerevisiae (strain ATCC 204508 / S288c) (Baker's yeast)",
            "Arabidopsis thaliana (Mouse-ear cress)", "Rattus norvegicus (Rat)"]
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    prev = None
    with gzip.open(a.out, "wt") as f:
        f.write("Entry\tEntry Name\tOrganism\tLength\tSequence\tSubcellular location [CC]\n")
        for i in range(a.n):
            cls = rng.choice(names, p=probs)
            s = make_seq(rng, cls)
            r = rng.random()
            if r < 0.02:
                s = s[:40] + "X" + s[41:]  # non-standard residue
            elif r < 0.04 and prev:
                s = prev  # duplicate sequence (e.g. orthologue entry)
            loc = "" if rng.random() < 0.15 else location_text(rng, cls)
            acc = f"Q{rng.integers(0, 10**5):05d}{i % 10}"
            f.write(f"{acc}\t{acc}_SYN\t{rng.choice(orgs)}\t{len(s)}\t{s}\t{loc}\n")
            prev = s
    print(f"wrote {a.n:,} rows -> {a.out}")


if __name__ == "__main__":
    main()

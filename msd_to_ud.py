#!/usr/bin/env python3
"""Corpus-specific Old Serbian MSD -> UD FEATS converter, Python 3.9+.

The rules were inferred from old-serbian-msd-inventory.tsv and its word/lemma
examples. They are NOT an official historical Serbian tagset specification.
Run 'audit' to inspect every rule; 'convert' converts a file or directory.
Original FORM, LEMMA, UPOS, XPOS and sentence order are preserved.
"""
import argparse
import csv
import json
import re
import sys
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile

GENDER = {"m": "Masc", "f": "Fem", "n": "Neut"}
NUMBER = {"s": "Sing", "d": "Dual", "p": "Plur"}
CASE = {"n": "Nom", "g": "Gen", "d": "Dat", "a": "Acc",
        "v": "Voc", "l": "Loc", "i": "Ins"}
DEGREE = {"p": "Pos", "c": "Cmp", "s": "Sup"}
TENSE = {"a": "Past", "e": "Imp", "f": "Fut", "r": "Pres"}
# Only lexical distinctions supported by the inventory's examples.
TOTAL = {"вьсь", "вьсакь", "вьсачьскь", "кьждо", "кьжде", "кыижде"}
EMPHATIC = {"самь"}
INDEFINITE = {"нѣкыи"}
NEGATIVE = {"ничьто", "ничьтоже"}
CARDINAL = {"ѥдинь", "два", "три", "триѥ", "четыре", "четыри",
            "петь", "седмь", "осмь", "два на десете", "четыре десете и петь",
            "три сьта", "деветь десеть и деветь", "шесть на десете",
            "шесть тысушть осмь сьть осмь д"}
ORDINAL = {"прьвь", "прьвыи", "вьторь", "дроугыи", "другыи",
           "третии", "четврьтыи", "петыи", "шестыи", "деветыи", "десетыи"}
# 'другыи' can also mean 'other'; in numeral-tagged tokens the ordinal reading
# is plausible but not always guaranteed. 'оба', 'обои' are left unresolved.

@dataclass(frozen=True)
class Result:
    feats: str
    status: str
    note: str = ""

    def train(self, policy="strict"):
        return self.status in {"decoded", "empty", "existing"} or (
            policy == "available" and self.status == "partial"
            and self.feats != "_"
        )

def bundle(features):
    return "|".join(f"{k}={v}" for k, v in sorted(features.items(),
                                                 key=lambda x: x[0].lower())) or "_"

def normalize_tag(tag):
    # The adjective initial A in this corpus is Cyrillic U+0410.
    # Normalize only the tag, never the text or original XPOS.
    return unicodedata.normalize("NFC", tag.strip()).replace("А", "A")

def normalize_lemma(lemma):
    return unicodedata.normalize("NFC", lemma or "").lower().strip()

def decode(msd, upos, lemma="", form="", overrides=None):
    """Return Result(feats, status, note). Status is conversion coverage,
    not a guarantee of exhaustive or independently verified UD annotation.

    decoded: explicit positions interpreted; empty: genuinely no FEATS
    expected; partial: only some features reliable; unencoded: recognized
    coarse tag without reliable features; unknown: missing/unrecognized.
    """
    t = normalize_tag(msd)
    u = upos.strip().upper()
    l = normalize_lemma(lemma)
    if overrides:
        for key in [(u, t, l), (u, t, "")]:
            if key in overrides:
                return overrides[key]

    def make(f, status="decoded", note=""):
        return Result(bundle(f), status, note)

    def nominal(gender, number, case):
        f = {"Case": CASE[case]}
        if gender and gender != "-":
            f["Gender"] = GENDER[gender]
        if number and number != "-":
            f["Number"] = NUMBER[number]
        return f

    if t in ("", "_", "X") or u == "X":
        return make({}, "unknown", "Missing or unclassified source annotation")

    if u in {"NOUN", "PROPN"}:
        m = re.fullmatch(r"N[cp]([mfn])([sdp])([ngdavli])", t)
        if m:
            return make(nominal(*m.groups()))
        m = re.fullmatch(r"N[cp]([mfn])([ngdavli])", t)
        if m:
            return make(nominal(m[1], "", m[2]), "partial",
                        "Number omitted; examples include plural-only nouns/names")

    if u == "ADJ":
        m = re.fullmatch(r"Ag([pcs])([mfn])([sdp])([ngdavli])", t)
        if m:
            f = nominal(*m.groups()[1:])
            f["Degree"] = DEGREE[m[1]]
            return make(f, note="Degree inferred from full MSD positional pattern")
        if t == "Agp":
            return make({}, "unencoded",
                        "Bare Agp includes comparative examples; degree/agreement not safely recoverable")

    if u == "NUM":
        m = re.fullmatch(r"Mlo([mfn])([sdp])([ngdavli])", t)
        if m or t == "Ml":
            f = nominal(*m.groups()) if m else {}
            if l in CARDINAL:
                f["NumType"] = "Card"
            elif l in ORDINAL:
                f["NumType"] = "Ord"
            # Mlo contains both cardinal and ordinal forms; do not map o to Ord.
            if not m:
                return make(f, "partial" if f else "unencoded",
                            "Ml lacks agreement; numeral type only from limited lemma list")
            if "NumType" not in f:
                return make(f, "partial", "Mlo is mixed cardinal/ordinal; NumType not identifiable from XPOS")
            return make(f, "decoded", "NumType inferred from attested lemma, not XPOS alone")

    if u in {"PRON", "DET"}:
        m = re.fullmatch(r"P-([qr])([mfn])([sdp])([ngdavli])", t)
        if m:
            f = nominal(*m.groups()[1:])
            f["PronType"] = {"q": "Int", "r": "Rel"}[m[1]]
            return make(f)
        m = re.fullmatch(r"P([di])-([mfn])([sdp])([ngdavli])", t)
        if m:
            f = nominal(*m.groups()[1:])
            if m[1] == "d":
                # Some demonstrative-tagged lemmas are not strictly deictic.
                if l == "инь":
                    f["PronType"] = "Ind"
                    return make(f, "partial", "Lemma инь has non-demonstrative reading; review in context")
                f["PronType"] = "Dem"
                return make(f)
            if l in TOTAL:
                f["PronType"] = "Tot"
            elif l in EMPHATIC:
                f["PronType"] = "Emp"
            else:
                return make(f, "partial", "Pi mixes total/emphatic; subtype requires lemma or context")
            return make(f, "decoded", "PronType inferred from attested lemma, not XPOS alone")
        m = re.fullmatch(r"Pp([123])([mfn-])([sdp])([ngdavli])", t)
        if m:
            f = nominal(*m.groups()[1:])
            f.update(Person=m[1], PronType="Prs")
            return make(f)
        m = re.fullmatch(r"Ps([123])([mfn-])([sdp])([ngdavli])", t)
        if m:
            f = nominal(*m.groups()[1:])
            f.update(Person=m[1], Poss="Yes", PronType="Prs")
            # Person is the possessor's person. Number is agreement with
            # the possessed noun; do not infer possessor number.
            return make(f, "partial" if m[2] == "-" else "decoded",
                        "Possessor person encoded; agreement gender absent" if m[2]=="-" else
                        "Person is possessor person; Number is agreement, not possessor number")
        # Long reflexive series: Px--sa = se; Px--sa + final case = sebe.
        if t == "Px--sa":
            return make({"Case": "Acc", "PronType": "Prs", "Reflex": "Yes"},
                        note="Reflexive clitic; s is not subject number")
        m = re.fullmatch(r"Px--sa([ngdavli])", t)
        if m:
            return make({"Case": CASE[m[1]], "PronType": "Prs", "Reflex": "Yes"},
                        note="Final position gives reflexive case; no Number/Gender")
        m = re.fullmatch(r"Px-([sdp])([ngdavli])", t)
        if m:
            f = nominal("", *m.groups())
            f.update(Poss="Yes", PronType="Prs", Reflex="Yes")
            return make(f, "partial", "Reflexive possessive; agreement gender absent")
        if t == "P":
            f = {}
            if l in INDEFINITE:
                f["PronType"] = "Ind"
            elif l in NEGATIVE:
                f["PronType"] = "Neg"
            return make(f, "partial" if f else "unencoded",
                        "Bare P mixes pronoun types and lacks agreement")

    if u in {"VERB", "AUX"}:
        # Vm = main verb; Va (auxiliary) permitted for a future corpus using
        # the same slot scheme, but not present in the supplied inventory.
        if re.fullmatch(r"V[ma]n", t):
            return make({"VerbForm": "Inf"})
        m = re.fullmatch(r"V[ma]([aefrm])([123])?([sdp])?", t)
        if m:
            kind, person, number = m.groups()
            f = {"VerbForm": "Fin", "Mood": "Imp" if kind == "m" else "Ind"}
            if kind in TENSE:
                f["Tense"] = TENSE[kind]
            if person:
                f["Person"] = person
            if number:
                f["Number"] = NUMBER[number]
            # The bare aorist tag includes ambiguous by-forms.
            if kind == "a" and not person and not number:
                del f["Mood"]
                return make(f, "partial", "Bare aorist includes ambiguous by-forms; mood/person/number unresolved")
            if not person or not number:
                return make(f, "partial", "Finite verb lacks explicit person and/or number")
            return make(f, note="Aspect/voice not encoded; imperfect mapped to Tense=Imp")
        if re.fullmatch(r"V[ma]p", t):
            return make({"VerbForm": "Part"}, "partial",
                        "Bare participle; tense, voice and agreement not encoded")
        m = re.fullmatch(r"V[ma]p([mfn])([sdp])([ngdavli])", t)
        if m:
            f = nominal(*m.groups())
            f["VerbForm"] = "Part"
            # Many examples are passive, but no explicit voice slot is
            # available. Do not assign voice or tense from tag length.
            return make(f, "partial", "Inflected participle; tense/voice not independently encoded")
        if t in {"Vm", "Va"}:
            return make({}, "unencoded", "Bare verb; examples suggest l-participles but tag does not specify form")

    if u == "PUNCT" and t == "Z":
        return make({}, "empty", "Punctuation")
    if u in {"CCONJ", "SCONJ"} and t in {"Cc", "Cs"}:
        note = "Conjunction category has no encoded inflection"
        if t == "Cs" and u == "CCONJ":
            note += "; possible UPOS mismatch (Cs commonly subordinating); UPOS preserved"
        return make({}, "empty", note)
    if u == "ADP" and t == "S":
        return make({}, "unencoded", "Adposition tag lacks governed case/type")
    if u == "PART" and t == "Q":
        return make({}, "unencoded", "Particle tag lacks polarity/type")
    if u == "ADV" and t == "Rgp":
        return make({}, "unencoded", "Rgp includes comparative and non-gradable examples; Degree unsafe")
    return make({}, "unknown", "Unrecognized UPOS/XPOS combination; review")

def msd_to_feats(msd, upos, lemma="", form=""):
    """Compatibility with the earlier converter: (FEATS, unresolved notes)."""
    r = decode(msd, upos, lemma, form)
    return r.feats, [r.note] if r.status in {"partial", "unencoded", "unknown"} else []

def load_overrides(path):
    if not path:
        return {}
    out = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as src:
        for row in csv.DictReader(src, delimiter="\t"):
            key = (row["UPOS"].strip().upper(), normalize_tag(row["XPOS"]),
                   normalize_lemma(row.get("LEMMA", "")))
            status = row.get("Status") or "decoded"
            feats = row["FEATS"] or "_"
            if status not in {"decoded", "empty", "partial", "unencoded", "unknown"}:
                raise ValueError(f"Invalid override status: {status}")
            if feats != "_":
                parts = feats.split("|")
                if any(not re.fullmatch(r"[A-Z][A-Za-z0-9]*(?:\[[a-z]+\])?=[A-Za-z0-9]+(?:,[A-Za-z0-9]+)*", p) for p in parts):
                    raise ValueError(f"Invalid override FEATS: {feats}")
                keys = [p.split("=", 1)[0] for p in parts]
                if len(keys) != len(set(keys)):
                    raise ValueError(f"Duplicate feature in override: {feats}")
                feats = bundle(dict(p.split("=", 1) for p in parts))
            if (status == "decoded" and feats == "_") or (
                status in {"empty", "unencoded", "unknown"} and feats != "_"
            ):
                raise ValueError(f"Inconsistent override status/FEATS: {key}")
            if key in out:
                raise ValueError(f"Duplicate override: {key}")
            out[key] = Result(feats, status, row.get("Note") or "Manual override")
    return out

def mark_misc(misc, result, policy):
    parts = [] if misc in ("", "_") else misc.split("|")
    parts = [p for p in parts if not p.startswith(("MSDFeatStatus=", "MSDFeatTrain="))]
    parts += [f"MSDFeatStatus={result.status}",
              f"MSDFeatTrain={'Yes' if result.train(policy) else 'No'}"]
    return "|".join(parts)

def atomic_text(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(mode="w", encoding="utf-8", newline="\n",
                                dir=path.parent, delete=False) as f:
            temporary = Path(f.name)
            f.write(data)
        temporary.replace(path)
    finally:
        if temporary and temporary.exists():
            temporary.unlink()

def convert_file(source, destination, *, variant=None, policy="strict",
                 overwrite_existing=False, markers=True, overrides=None):
    """Convert 5- or 10-column files. Reject other layouts, preserve rows/order.
    variant: only convert sentences whose # variant = NAME matches NAME.
    """
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Use a separate output file; original data is never overwritten")
    counts, by_tag, features = Counter(), Counter(), Counter()
    unknown_examples = {}
    rows = []
    current_variant = None
    for line_no, line in enumerate(source.read_text(encoding="utf-8-sig").split("\n"), 1):
        if line.endswith("\r"):
            line = line[:-1]
        if not line.strip():
            rows.append("")
            current_variant = None
            continue
        if line.startswith("#"):
            m = re.match(r"^#\s*variant\s*=\s*(.*?)\s*$", line)
            if m:
                current_variant = m[1]
            rows.append(line)
            continue
        cols = line.split("\t")
        if len(cols) not in (5, 10):
            raise ValueError(f"{source}:{line_no}: {len(cols)} columns; expected 5 or 10")
        if variant is not None and current_variant != variant:
            if len(cols) != 10:
                raise ValueError(f"{source}:{line_no}: non-selected variant has only 5 columns")
            rows.append(line)
            continue
        if len(cols) == 5:
            cols.extend(["_"] * 5)
        if not re.fullmatch(r"[1-9][0-9]*", cols[0]):
            if not re.fullmatch(r"[1-9][0-9]*-[1-9][0-9]*|[0-9]+\.[1-9][0-9]*", cols[0]):
                raise ValueError(f"{source}:{line_no}: invalid token ID {cols[0]!r}")
            rows.append("\t".join(cols))  # MWT ranges and empty nodes unchanged.
            continue
        counts["tokens"] += 1
        if cols[5] not in ("", "_") and not overwrite_existing:
            result = Result(cols[5], "existing", "Kept existing FEATS (not revalidated)")
        else:
            result = decode(cols[4], cols[3], cols[2], cols[1], overrides)
        cols[5] = result.feats
        if markers:
            cols[9] = mark_misc(cols[9], result, policy)
        counts[result.status] += 1
        if result.feats != "_":
            counts["with_features"] += 1
            features.update(result.feats.split("|"))
        if result.train(policy):
            counts["train_yes"] += 1
        else:
            counts["train_no"] += 1
        by_tag[(cols[3], cols[4], result.status, result.feats, result.note)] += 1
        if result.status == "unknown":
            key = (cols[3], cols[4])
            unknown_examples.setdefault(key, (line_no, cols[1], cols[2]))
        rows.append("\t".join(cols))
    if not counts["tokens"]:
        raise ValueError(f"No integer-ID tokens selected in {source}; check --variant and input")
    report = {
        "source": str(source), "destination": str(destination),
        "variant": variant, "policy": policy, "statistics": dict(counts),
        "feature_counts": dict(features.most_common()),
        "mappings": [{"UPOS": u, "XPOS": x, "Status": status,
                      "FEATS": feats, "Note": note, "Frequency": n}
                     for (u, x, status, feats, note), n in by_tag.most_common()],
        "unknown_examples": [{"UPOS": u, "XPOS": x, "Line": row[0],
                              "FORM": row[1], "LEMMA": row[2]}
                             for (u, x), row in unknown_examples.items()]
    }
    atomic_text(destination, "\n".join(rows).rstrip("\n") + "\n\n")
    atomic_text(Path(str(destination) + ".json"),
                json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(f"{source.name} -> {destination}: {dict(counts)}")
    return report

def audit_inventory(source, destination, overrides=None):
    """Generate an inspectable table, covering every input inventory row.
    Frequency is from the inventory. Example-specific values are illustrative,
    not estimates of token-level distribution.
    """
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        raise ValueError("Use a separate audit file")
    destination.parent.mkdir(parents=True, exist_ok=True)
    tag_counts, token_counts = Counter(), Counter()
    with source.open(encoding="utf-8-sig", newline="") as fi, destination.open("w", encoding="utf-8", newline="") as fo:
        reader = csv.DictReader(fi, delimiter="\t")
        fields = ["UPOS", "XPOS", "Frequency", "TagOnlyFEATS", "TagOnlyStatus",
                  "TrainStrictTagOnly", "Note", "ExampleSpecificFEATS", "Examples"]
        writer = csv.DictWriter(fo, delimiter="\t", fieldnames=fields)
        writer.writeheader()
        for row in reader:
            u, x, n = row["UPOS"], row["XPOS"], int(row["Frequency"])
            r = decode(x, u, overrides=overrides)
            observed = set()
            for item in row.get("Examples", "").split("; "):
                match = re.fullmatch(r"(.*?) \((.*)\)", item)
                if match:
                    example = decode(x, u, match[2], match[1], overrides)
                    if example != r:
                        observed.add(f"{match[2]}: {example.feats} ({example.status})")
            writer.writerow({"UPOS": u, "XPOS": x, "Frequency": n,
                             "TagOnlyFEATS": r.feats, "TagOnlyStatus": r.status,
                             "TrainStrictTagOnly": "Yes" if r.train() else "No",
                             "Note": r.note,
                             "ExampleSpecificFEATS": "; ".join(sorted(observed)),
                             "Examples": row.get("Examples", "")})
            tag_counts[r.status] += 1
            token_counts[r.status] += n
    summary = {"tag_rows": sum(tag_counts.values()),
               "tokens": sum(token_counts.values()),
               "tag_only_rows_by_status": dict(tag_counts),
               "tag_only_tokens_by_status": dict(token_counts)}
    print(json.dumps(summary, indent=2))
    return summary

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    conv = sub.add_parser("convert", help="Convert one CoNLL-U file or a directory recursively")
    conv.add_argument("source", type=Path)
    conv.add_argument("destination", type=Path)
    conv.add_argument("--variant", help="Only convert this # variant in a mixed file")
    conv.add_argument("--policy", choices=("strict", "available"), default="strict",
                      help="Eligibility marker: strict excludes partial; available includes nonempty partial")
    conv.add_argument("--overwrite-existing", action="store_true",
                      help="Replace prior FEATS rather than keep existing nonempty fields")
    conv.add_argument("--no-markers", action="store_true", help="Do not add MISC eligibility/status markers")
    conv.add_argument("--overrides", type=Path, help="Reviewed TSV: UPOS XPOS [LEMMA] FEATS [Status] [Note]")
    audit = sub.add_parser("audit", help="Audit supplied inventory without changing corpus files")
    audit.add_argument("inventory", type=Path)
    audit.add_argument("output", type=Path)
    audit.add_argument("--overrides", type=Path)
    # Backward compatibility: python msd_to_ud.py input.conllu output.conllu
    argv = sys.argv[1:]
    if argv and argv[0] not in {"convert", "audit", "-h", "--help"}:
        argv.insert(0, "convert")
    args = parser.parse_args(argv)
    overrides = load_overrides(args.overrides)
    if args.command == "audit":
        audit_inventory(args.inventory, args.output, overrides)
        return
    kwargs = dict(variant=args.variant, policy=args.policy,
                  overwrite_existing=args.overwrite_existing,
                  markers=not args.no_markers, overrides=overrides)
    if args.source.is_dir():
        if args.destination.resolve().is_relative_to(args.source.resolve()):
            parser.error("Output directory must be outside source directory")
        files = sorted(args.source.rglob("*.conllu"))
        if not files:
            parser.error("No .conllu files found")
        for path in files:
            convert_file(path, args.destination / path.relative_to(args.source), **kwargs)
    else:
        convert_file(args.source, args.destination, **kwargs)

if __name__ == "__main__":
    main()

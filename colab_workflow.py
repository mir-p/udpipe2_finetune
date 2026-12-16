"""Small, model-independent data/orchestration helpers for UDPipe 2 Colab.

Keep this module in your adaptation-code repository, beside the training and
inference drivers. It never changes original corpora or model weights.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import numpy as np

VARIANT_RE = re.compile(r"^#\s*variant\s*=\s*(\S+)\s*$")
SENT_ID_RE = re.compile(r"^#\s*sent_id\s*=")
WORD_ID = re.compile(r"^[1-9]\d*$")
EXTRA_ID = re.compile(r"^(?:[1-9]\d*-[1-9]\d*|\d+\.[1-9]\d*)$")


def run(command, *, cwd=None, log=None, env=None):
    """Stream stdout and stderr together; persist logs even on failure."""
    command = [str(x) for x in command]
    environment = os.environ.copy()
    environment.update({"TF_USE_LEGACY_KERAS": "1",
                        "TF_FORCE_GPU_ALLOW_GROWTH": "true",
                        "PYTHONUNBUFFERED": "1"})
    environment.update(env or {})
    print("Running:", " ".join(command), flush=True)
    with ExitStack() as stack:
        out = None
        if log is not None:
            log = Path(log)
            log.parent.mkdir(parents=True, exist_ok=True)
            out = stack.enter_context(log.open("a", encoding="utf-8"))
            out.write("\n" + " ".join(command) + "\n")
        process = subprocess.Popen(command, cwd=cwd, env=environment,
                                   stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True,
                                   encoding="utf-8", errors="replace", bufsize=1)
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                if out:
                    out.write(line)
                    out.flush()
            code = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
        if code:
            raise RuntimeError(f"Exit {code}: {command[1] if len(command)>1 else command[0]}"
                               + (f"; see {log}" if log else ""))


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _atomic(path, callback):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix="." + path.name + ".", suffix=".tmp",
                                dir=path.parent)
    os.close(fd)
    tmp = Path(name)
    try:
        callback(tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def save_json(path, obj):
    _atomic(path, lambda p: p.write_text(json.dumps(obj, ensure_ascii=False,
                                                  indent=2) + "\n", encoding="utf-8"))


def copy_atomic(source, destination):
    source, destination = Path(source), Path(destination)
    if source.resolve() == destination.resolve():
        return
    _atomic(destination, lambda p: shutil.copyfile(source, p))


@dataclass(frozen=True)
class Sentence:
    lines: tuple[str, ...]
    forms: tuple[str, ...]
    variant: str | None
    sent_id: str | None

    @property
    def length(self):
        return len(self.forms)


def read_conllu(path):
    """Validate integer IDs and 5/10-column rows; normalize only 5-col rows.
    Non-word MWT and empty-node rows stay in CoNLL-U but have no embeddings.
    Reject comment-only sentence blocks to avoid the zero-word loader error.
    """
    path = Path(path)
    sentences = []
    lines, forms = [], []
    variant, sent_id = None, None
    def finish(line_no):
        nonlocal lines, forms, variant, sent_id
        if not lines:
            return
        if not forms:
            raise ValueError(f"{path}:{line_no}: sentence has no integer-ID words")
        sentences.append(Sentence(tuple(lines), tuple(forms), variant, sent_id))
        lines, forms, variant, sent_id = [], [], None, None
    with path.open(encoding="utf-8-sig") as src:
        for line_no, raw in enumerate(src, 1):
            line = raw.rstrip("\r\n")
            if not line.strip():
                finish(line_no)
                continue
            if line.startswith("#"):
                match = VARIANT_RE.fullmatch(line)
                if match:
                    if forms:
                        raise ValueError(f"{path}:{line_no}: variant after token rows")
                    if variant and match[1] != variant:
                        raise ValueError(f"{path}:{line_no}: conflicting variants")
                    variant = match[1]
                if SENT_ID_RE.match(line):
                    sent_id = line.split("=", 1)[1].strip()
                lines.append(line)
                continue
            cols = line.split("\t")
            if len(cols) == 5:
                cols += ["_"] * 5
            if len(cols) != 10:
                raise ValueError(f"{path}:{line_no}: expected 5 or 10 columns, got {len(cols)}: {line!r}")
            if WORD_ID.fullmatch(cols[0]):
                if int(cols[0]) != len(forms) + 1:
                    raise ValueError(f"{path}:{line_no}: nonconsecutive word ID {cols[0]}")
                if not cols[1]:
                    raise ValueError(f"{path}:{line_no}: missing FORM")
                forms.append(cols[1])
            elif not EXTRA_ID.fullmatch(cols[0]):
                raise ValueError(f"{path}:{line_no}: invalid ID {cols[0]!r}")
            lines.append("\t".join(cols))
        finish(line_no + 1 if 'line_no' in locals() else 1)
    if not sentences:
        raise ValueError(f"Empty corpus: {path}")
    return sentences


def forms_hash(sentences):
    """Hash ordered sentences and their exact integer-ID FORMs, not labels."""
    digest = hashlib.sha256()
    for sentence in sentences:
        digest.update((json.dumps(sentence.forms, ensure_ascii=False,
                                  separators=(",", ":")) + "\n").encode("utf-8"))
    return digest.hexdigest()


def add_variant(sentence, variant, name=None):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", variant):
        raise ValueError(f"Invalid variant: {variant}")
    lines = [line for line in sentence.lines if not VARIANT_RE.fullmatch(line)]
    if name:
        lines = [line for line in lines if not SENT_ID_RE.match(line)]
        lines.insert(0, f"# sent_id = {name}")
    lines.insert(0, f"# variant = {variant}")
    return Sentence(tuple(lines), sentence.forms, variant, name or sentence.sent_id)


def write_conllu(sentences, destination):
    def write(path):
        with path.open("w", encoding="utf-8", newline="\n") as out:
            for sentence in sentences:
                out.write("\n".join(sentence.lines) + "\n\n")
    _atomic(destination, write)


def archive_path(conllu):
    return Path(str(conllu) + ".npz")


def meta_path(archive):
    return Path(str(archive) + ".meta.json")


def validate_npz(archive, sentences, dimension, *, finite=True):
    """Validate every array in the order UDPipe's dataset loader consumes it."""
    archive = Path(archive)
    with np.load(archive, allow_pickle=False) as data:
        if len(data.files) != len(sentences):
            raise ValueError(f"{archive}: {len(data.files)} arrays for {len(sentences)} sentences")
        if len(set(data.files)) != len(data.files):
            raise ValueError(f"{archive}: duplicate array keys")
        for idx, (key, sentence) in enumerate(zip(data.files, sentences)):
            array = data[key]
            if array.shape != (sentence.length, dimension):
                raise ValueError(f"{archive}: sentence {idx+1}, {key}: got {array.shape}, "
                                 f"expected {(sentence.length, dimension)}")
            if not np.issubdtype(array.dtype, np.floating):
                raise ValueError(f"{archive}: {key} has dtype {array.dtype}")
            if finite and not np.isfinite(array).all():
                raise ValueError(f"{archive}: {key} has nonfinite values")
    return {"sentences": len(sentences), "tokens": sum(s.length for s in sentences)}


def verify_provenance(archive, sentences, model, dimension, allow_legacy):
    sidecar = meta_path(archive)
    if sidecar.exists():
        meta = json.loads(sidecar.read_text(encoding="utf-8"))
        expected = {"embedding_model": model, "forms_sha256": forms_hash(sentences),
                    "embedding_dim": dimension}
        for key, value in expected.items():
            if meta.get(key) != value:
                raise ValueError(f"{sidecar}: {key} does not match requested input/config")
        return str(meta.get("provenance", "provided_with_metadata"))
    if not allow_legacy:
        raise ValueError("No matching .npz.meta.json; set TRUST_PROVIDED_EMBEDDINGS=True "
                         "only if you know the original model and sentence order are correct")
    return "provided_user_attested"


@dataclass(frozen=True)
class EmbeddingConfig:
    model: str
    dimension: int
    script: Path
    cache: Path
    local: Path
    batch_size: int = 32
    mode: str = "auto"   # auto, provided, generate
    trust_provided: bool = False
    service_revision: str = "unrecorded"


def obtain_embeddings(conllu, sentences, supplied, cfg):
    """Reuse an explicit/adjacent validated archive or a content-addressed cache.
    'generate' ignores supplied data but reuses our own matching cached result.
    'provided' allows a matching cache or supplied archive; never computes.
    """
    if cfg.mode not in {"auto", "provided", "generate"}:
        raise ValueError(f"Unknown embedding mode: {cfg.mode}")
    form_sha = forms_hash(sentences)
    config_string = json.dumps([cfg.model, cfg.dimension, form_sha,
                                cfg.service_revision], ensure_ascii=False)
    cache_key = hashlib.sha256(config_string.encode()).hexdigest()
    local = cfg.local / f"{cache_key}.npz"
    persistent = cfg.cache / f"{cache_key}.npz"
    expected = {"embedding_model": cfg.model, "forms_sha256": form_sha,
                "embedding_dim": cfg.dimension}
    local.parent.mkdir(parents=True, exist_ok=True)

    def use(candidate, allow_legacy=False):
        provenance = verify_provenance(candidate, sentences, cfg.model,
                                        cfg.dimension, allow_legacy)
        validate_npz(candidate, sentences, cfg.dimension)
        if candidate.resolve() != local.resolve():
            copy_atomic(candidate, local)
        metadata = {**expected, "provenance": provenance,
                    "service_revision": cfg.service_revision,
                    "original_archive": str(candidate)}
        save_json(meta_path(local), metadata)
        print(f"Embeddings reused: {candidate} ({provenance})", flush=True)
        return local

    candidates = [(local, False), (persistent, False)]
    if cfg.mode == "generate":
        def generated(p):
            try:
                return json.loads(meta_path(p).read_text()).get("provenance") == "generated"
            except (OSError, ValueError):
                return False
        candidates = [(p, trust) for p, trust in candidates if generated(p)]
    elif supplied is not None:
        candidates.insert(0, (Path(supplied), cfg.trust_provided))
    seen = set()
    for candidate, trust in candidates:
        if candidate in seen or not candidate.exists():
            continue
        seen.add(candidate)
        try:
            return use(candidate, trust)
        except (ValueError, OSError, EOFError, zipfile.BadZipFile, KeyError) as err:
            print(f"Archive rejected: {candidate}: {err}", flush=True)

    if cfg.mode == "provided":
        raise RuntimeError(f"No valid provided archive for {conllu}")
    if not cfg.script.is_file():
        raise FileNotFoundError(cfg.script)
    # A generated archive is written to a fresh temporary path, validated
    # completely, and then moved. A failed subprocess cannot clobber a cache.
    with tempfile.TemporaryDirectory(dir=cfg.local) as temporary:
        temp = Path(temporary) / "embeddings.npz"
        run([sys.executable, "-u", cfg.script, "--format=conllu",
             f"--model={cfg.model}", f"--batch_size={cfg.batch_size}",
             conllu, temp], cwd=cfg.script.parent)
        validate_npz(temp, sentences, cfg.dimension)
        copy_atomic(temp, local)
    metadata = {**expected, "provenance": "generated",
                "service_revision": cfg.service_revision}
    save_json(meta_path(local), metadata)
    copy_atomic(local, persistent)
    save_json(meta_path(persistent), metadata)
    print(f"Generated and cached: {persistent}", flush=True)
    return local


@dataclass
class Prepared:
    source: Path
    conllu: Path
    archive: Path
    sentences: list[Sentence]


def expand_spec(spec):
    """Split spec = file, directory of files, or {conllu: file, npz: file}."""
    explicit = None
    if isinstance(spec, dict):
        path = Path(spec["conllu"])
        explicit = Path(spec["npz"]) if spec.get("npz") else None
    else:
        path = Path(spec)
    if path.is_file():
        return [(path, explicit or archive_path(path))]
    if path.is_dir() and explicit is None:
        files = sorted(path.rglob("*.conllu"))
        if files:
            return [(f, archive_path(f)) for f in files]
    raise FileNotFoundError(f"No dataset files at {path}")


def prepare_file(source, supplied, variant, work, cfg, *, converter=None,
                 converter_args=()):
    source = Path(source)
    raw = read_conllu(source)
    variant_sentences = [add_variant(s, variant) for s in raw] if variant else raw
    if any(s.variant is None for s in variant_sentences):
        raise ValueError(f"Every sentence in mixed corpus {source} requires # variant")
    key = hashlib.sha256(f"{source.resolve()}|{variant}|{sha256_file(source)}".encode()).hexdigest()[:16]
    path = Path(work) / f"{variant or 'mixed'}-{key}.conllu"
    write_conllu(variant_sentences, path)
    if converter:
        target = path.with_suffix(".converted.conllu")
        run([sys.executable, "-u", converter, "convert", path, target,
             *converter_args])
        converted = read_conllu(target)
        if forms_hash(converted) != forms_hash(variant_sentences):
            raise ValueError("Converter changed the ordered token sequences; embeddings cannot be reused")
        if [s.variant for s in converted] != [s.variant for s in variant_sentences]:
            raise ValueError("Converter changed variant assignments")
        path, variant_sentences = target, converted
    archive = obtain_embeddings(path, variant_sentences, supplied, cfg)
    return Prepared(source, path, archive, variant_sentences)


def prepare_split(corpora, split, work, cfg, code_root, *, variants=None):
    result = {}
    for variant, data in corpora.items():
        if variants is not None and variant not in variants:
            continue
        if not data.get(split):
            continue
        converter = Path(code_root) / data["converter"] if data.get("converter") else None
        result[variant] = [
            prepare_file(src, npz, variant, work, cfg, converter=converter,
                         converter_args=data.get("converter_args", ()))
            for src, npz in expand_spec(data[split])
        ]
    return result


def _write_npz(items, output, dimension):
    """Write .npz in exact sentence order while loading one array at a time."""
    def write(path):
        with ExitStack() as stack:
            sources = {}
            z = stack.enter_context(zipfile.ZipFile(
                path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1,
                allowZip64=True))
            for idx, (prepared, sent_idx, sentence) in enumerate(items):
                archive = prepared.archive
                if archive not in sources:
                    sources[archive] = stack.enter_context(np.load(archive, allow_pickle=False))
                data = sources[archive]
                array = data[data.files[sent_idx]]
                if array.shape != (sentence.length, dimension):
                    raise ValueError(f"Embedding misalignment at output sentence {idx+1}")
                with z.open(f"arr_{idx}.npy", "w", force_zip64=True) as f:
                    np.lib.format.write_array(f, array, allow_pickle=False)
    _atomic(output, write)


def sample_mixture(prepared, ratios, total_tokens, max_len, seed,
                   *, allow_oversample=False, long_policy="drop"):
    """Sample intact sentences; ratios are effective word tokens after limits.
    With keep, counts use min(length,max_len) to mirror UDPipe truncation.
    """
    ratios = {name: float(value) for name, value in ratios.items() if value != 0}
    if not ratios or any(not math.isfinite(x) or x <= 0 for x in ratios.values()) or not math.isclose(sum(ratios.values()), 1):
        raise ValueError("Positive proportions must sum to 1")
    if total_tokens <= 0 or max_len <= 0 or long_policy not in {"drop", "keep"}:
        raise ValueError("Positive budget/max length and drop/keep policy required")
    rng = random.Random(seed)
    selected, stats = [], {}
    for variant, proportion in ratios.items():
        pool = [(p, i, s) for p in prepared.get(variant, [])
                for i, s in enumerate(p.sentences)]
        excluded = [s for _, _, s in pool if s.length > max_len]
        if long_policy == "drop":
            pool = [item for item in pool if item[2].length <= max_len]
        budget = round(total_tokens * proportion)
        if budget < 1:
            raise ValueError(f"Token budget too small for {variant}")
        capacity = sum(min(s.length, max_len) for _, _, s in pool)
        if not capacity or (capacity < budget and not allow_oversample):
            raise ValueError(f"{variant}: only {capacity:,} eligible tokens for budget "
                             f"{budget:,}; reduce budget or set ALLOW_OVERSAMPLE=True")
        subtotal, sample = 0, []
        while subtotal < budget:
            shuffled = list(pool)
            rng.shuffle(shuffled)
            for item in shuffled:
                sample.append(item)
                subtotal += min(item[2].length, max_len)
                if subtotal >= budget:
                    break
        stats[variant] = {"requested": budget, "effective_tokens": subtotal,
                          "raw_tokens": sum(s.length for _, _, s in sample),
                          "sentences": len(sample), "eligible_token_capacity": capacity,
                          "long_sentences_in_source": len(excluded),
                          "duplicates": len(sample) - len({(p.source, idx) for p, idx, _ in sample})}
        selected.extend(sample)
    rng.shuffle(selected)
    return selected, stats


def materialize_items(items, output, cfg, *, unique_ids=False):
    if not items:
        raise ValueError("No sampled sentences")
    output = Path(output)
    sentences = [add_variant(s, s.variant, f"mix_{i+1:08d}") if unique_ids else s
                 for i, (_, _, s) in enumerate(items)]
    write_conllu(sentences, output)
    archive = archive_path(output)
    _write_npz(items, archive, cfg.dimension)
    validate_npz(archive, sentences, cfg.dimension)
    origins = sorted({str(p.source) for p, _, _ in items})
    provenance = sorted({json.loads(meta_path(p.archive).read_text())["provenance"]
                         for p, _, _ in items})
    save_json(meta_path(archive), {
        "embedding_model": cfg.model, "embedding_dim": cfg.dimension,
        "forms_sha256": forms_hash(sentences),
        "provenance": "assembled:" + ",".join(provenance),
        "service_revision": cfg.service_revision, "source_files": origins})
    return Prepared(output, output, archive, sentences)


def prepare_training(corpora, ratios, token_budget, max_len, seed, work,
                     cfg, code_root, *, oversample=False, long_policy="drop",
                     prepared_train=None):
    work = Path(work)
    if prepared_train:
        pairs = expand_spec(prepared_train)
        if len(pairs) != 1:
            raise ValueError("Prepared mixture must be one CoNLL-U file")
        source, supplied = pairs[0]
        sentences = read_conllu(source)
        if any(s.variant is None for s in sentences):
            raise ValueError("Prepared mixture must label every sentence with # variant")
        path = work / "prepared-original.conllu"
        write_conllu(sentences, path)
        for variant, spec in corpora.items():
            if spec.get("converter") and any(s.variant == variant for s in sentences):
                output = work / f"prepared-converted-{variant}.conllu"
                run([sys.executable, "-u", Path(code_root) / spec["converter"],
                     "convert", path, output, "--variant", variant,
                     *spec.get("converter_args", ())])
                converted = read_conllu(output)
                if forms_hash(converted) != forms_hash(sentences) or [s.variant for s in converted] != [s.variant for s in sentences]:
                    raise ValueError("Converter changed forms/order or variants")
                path, sentences = output, converted
        # A supplied whole-mixture archive can be copied without resampling.
        staged = Prepared(source, path, obtain_embeddings(path, sentences, supplied, cfg), sentences)
        # Keep as-is to make an exact reproduction; report truncation clearly.
        stats = {}
        for variant in sorted({s.variant for s in sentences}):
            group = [s for s in sentences if s.variant == variant]
            stats[variant] = {"effective_tokens": sum(min(s.length, max_len) for s in group),
                              "raw_tokens": sum(s.length for s in group),
                              "sentences": len(group),
                              "long_sentences_in_source": sum(s.length > max_len for s in group)}
        if any(s.length > max_len for s in sentences):
            print("WARNING: existing mixture is preserved; UDPipe truncates sentences above "
                  f"{max_len} during training. Effective counts reported.")
        manifest = {"mode": "prepared", "source": str(source), "counts": stats,
                    "forms_sha256": forms_hash(sentences), "max_sentence_len": max_len}
        return staged, manifest

    sources = prepare_split(corpora, "train", work / "sources", cfg, code_root,
                            variants={v for v, ratio in ratios.items() if ratio > 0})
    items, stats = sample_mixture(sources, ratios, token_budget, max_len, seed,
                                  allow_oversample=oversample, long_policy=long_policy)
    staged = materialize_items(items, work / "train.conllu", cfg, unique_ids=True)
    manifest = {"mode": "sampled", "ratios": ratios, "budget": token_budget,
                "seed": seed, "max_sentence_len": max_len, "long_policy": long_policy,
                "oversample": oversample, "counts": stats,
                "forms_sha256": forms_hash(staged.sentences),
                "sentence_manifest": [{"position": i+1, "variant": s.variant,
                                       "source": str(p.source), "sentence_index": idx+1,
                                       "source_sent_id": s.sent_id}
                                      for i, (p, idx, s) in enumerate(items)]}
    return staged, manifest


def persist_pair(prepared, destination, manifest=None):
    """Refuse to replace a different stored corpus or embedding pair."""
    destination = Path(destination)
    archive = archive_path(destination)
    if destination.exists() and sha256_file(destination) != sha256_file(prepared.conllu):
        raise FileExistsError(f"Different corpus already exists: {destination}. Choose a new experiment name.")
    if archive.exists() and sha256_file(archive) != sha256_file(prepared.archive):
        # Identical embeddings can have different zip bytes. Check exact arrays.
        with np.load(archive, allow_pickle=False) as a, np.load(prepared.archive, allow_pickle=False) as b:
            if len(a.files) != len(b.files) or not all(np.array_equal(a[x], b[y]) for x, y in zip(a.files, b.files)):
                raise FileExistsError(f"Different embeddings already exist: {archive}")
    if manifest is not None:
        existing_manifest = destination.parent / "manifest.json"
        if existing_manifest.exists() and json.loads(existing_manifest.read_text()) != manifest:
            raise FileExistsError(f"Different mixture manifest already exists: {existing_manifest}. Choose a new experiment name.")
    if meta_path(archive).exists():
        expected = json.loads(meta_path(prepared.archive).read_text())
        actual = json.loads(meta_path(archive).read_text())
        if any(actual.get(key) != expected.get(key)
               for key in ("embedding_model","embedding_dim","forms_sha256")):
            raise FileExistsError(f"Different embedding metadata: {meta_path(archive)}")
    if not destination.exists():
        copy_atomic(prepared.conllu, destination)
    if not archive.exists():
        copy_atomic(prepared.archive, archive)
    if not meta_path(archive).exists():
        copy_atomic(meta_path(prepared.archive), meta_path(archive))
    if manifest is not None:
        save_json(destination.parent / "manifest.json", manifest)
    return destination


def show_counts(manifest):
    total = sum(v["effective_tokens"] for v in manifest["counts"].values())
    for name, count in manifest["counts"].items():
        print(f"{name:20s} {count['effective_tokens']:>9,} tokens "
              f"({count['effective_tokens']/total:6.2%}) | {count['sentences']:,} sentences")
    print(f"Total effective words: {total:,}")


def redact_gold(sentences):
    result = []
    for s in sentences:
        lines = []
        for line in s.lines:
            if line.startswith("#"):
                lines.append(line)
                continue
            cols = line.split("\t")
            if WORD_ID.fullmatch(cols[0]) or EXTRA_ID.fullmatch(cols[0]):
                cols[2:9] = ["_"] * 7
                # Preserve spacing only; remove annotation eligibility metadata.
                cols[9] = "|".join(x for x in cols[9].split("|")
                                   if x.startswith("SpaceAfter=")) or "_"
            lines.append("\t".join(cols))
        result.append(Sentence(tuple(lines), s.forms, s.variant, s.sent_id))
    return result


def predict_file(prepared, model, variant, output, inference_script, *, log=None,
                 batch_size=16):
    model, output = Path(model), Path(output)
    for name in ("weights.index", "mappings.pickle", "options.json"):
        if not (model / name).is_file():
            raise FileNotFoundError(model / name)
    if not list(model.glob("weights.data-*")):
        raise FileNotFoundError(f"Missing weights.data shards in {model}")
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(f"Prediction already exists: {output}")
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        conllu = Path(temp) / "input.conllu"
        write_conllu(redact_gold(prepared.sentences), conllu)
        # Use the same ordered sequences, and don't run BERT again.
        copy_atomic(prepared.archive, archive_path(conllu))
        pred = Path(temp) / "pred.conllu"
        run([sys.executable, "-u", inference_script, "--model", model,
             "--input", conllu, "--output", pred, "--variant", variant,
             "--batch_size", batch_size], cwd=Path(inference_script).parent, log=log)
        actual = read_conllu(pred)
        if forms_hash(actual) != forms_hash(prepared.sentences):
            raise ValueError("Predictions do not match input sentence/word sequence")
        copy_atomic(pred, output)
    return output


def word_rows(sentence):
    return [line.split("\t") for line in sentence.lines if not line.startswith("#")
            and WORD_ID.fullmatch(line.split("\t", 1)[0])]


def evaluate(gold, prediction, *, feats=False, xpos=True):
    """Exact-token accuracy and FEATS micro-F1; no dependency trees required."""
    original, predicted = read_conllu(gold), read_conllu(prediction)
    if forms_hash(original) != forms_hash(predicted):
        raise ValueError("Gold and predicted sentence/word sequences differ")
    good, total = Counter(), Counter()
    tp = fp = fn = 0
    fields = {"LEMMA": 2, "UPOS": 3}
    if xpos:
        fields["XPOS"] = 4
    if feats:
        fields["FEATS"] = 5
    for gsent, psent in zip(original, predicted):
        for g, p in zip(word_rows(gsent), word_rows(psent)):
            if g[:2] != p[:2]:
                raise ValueError(f"Token alignment differs: {g[:2]} vs {p[:2]}")
            for name, col in fields.items():
                if name == "FEATS":
                    if "MSDFeatTrain=No" in g[9].split("|"):
                        continue
                elif g[col] in {"", "_"}:
                    continue
                if name == "FEATS":
                    gf = set() if g[col] in {"", "_"} else set(g[col].split("|"))
                    pf = set() if p[col] in {"", "_"} else set(p[col].split("|"))
                    good[name] += gf == pf
                    tp += len(gf & pf); fp += len(pf - gf); fn += len(gf - pf)
                else:
                    good[name] += g[col] == p[col]
                total[name] += 1
    scores = {name: {"accuracy": good[name] / n, "correct": good[name], "tokens": n}
              for name, n in total.items() if n}
    if feats and (2*tp + fp + fn):
        scores["FEATS_micro_F1"] = 2*tp / (2*tp + fp + fn)
    return scores


def text_to_conllu(text_or_tokens, variant, destination):
    """Quick smoke test only: regex tokenization; one sentence; no normalization."""
    if isinstance(text_or_tokens, str):
        tokens = re.findall(r"(?:\w|[\u0300-\u036f\u0483-\u0489])+|[^\w\s]", text_or_tokens)
    else:
        tokens = list(text_or_tokens)
    if not tokens or any(not isinstance(t, str) or not t or "\t" in t or "\n" in t for t in tokens):
        raise ValueError("Supply nonempty text or an explicit sequence of tokens")
    lines = [f"# variant = {variant}", "# sent_id = demo"] + [
        "\t".join([str(i), t] + ["_"] * 8) for i, t in enumerate(tokens, 1)]
    sentence = Sentence(tuple(lines), tuple(tokens), variant, "demo")
    write_conllu([sentence], destination)
    return [sentence]

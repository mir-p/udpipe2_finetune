"""Fine-tune an existing UDPipe2 checkpoint on a prepared CoNLL-U/NPZ pair.

Corpus mixing and contextual embedding generation belong to the notebook.
This driver consumes the exact prepared mixture; it does not resample it.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from copy import deepcopy
import json
from pathlib import Path
import time

import numpy as np

from udpipe2_adaptation import (
    OBJECTIVES, TAG_FIELDS, eligible, get_network_class, read_corpus,
    restore_pretrained, save_model_weights, tf1, validate_embeddings,
)


def csv_set(s):
    return {x.strip() for x in s.split(",") if x.strip()}


def epoch_schedule(value):
    plan = []
    try:
        for part in value.split(","):
            count, lr = part.split(":")
            count, lr = int(count), float(lr)
            if count <= 0 or not np.isfinite(lr) or lr <= 0:
                raise ValueError()
            plan.extend([lr] * count)
    except ValueError:
        raise argparse.ArgumentTypeError("Use COUNT:LR[,COUNT:LR], e.g. 3:1e-4,2:1e-5")
    return plan


def read_options(model):
    for name in ("weights.index", "mappings.pickle", "options.json"):
        if not (model / name).is_file():
            raise FileNotFoundError(model / name)
    if not list(model.glob("weights.data-*")):
        raise FileNotFoundError(f"No weights.data-* files in {model}")
    return json.loads((model / "options.json").read_text(encoding="utf-8"))


def tags_from_options(options):
    raw = options["tags"]
    tags = raw.split(",") if isinstance(raw, str) else list(raw)
    if not tags or len(set(tags)) != len(tags) or set(tags) - set(TAG_FIELDS):
        raise ValueError(f"Unsupported original tag heads: {tags}")
    return tags


def append_value(words, mapping, value):
    if value not in mapping:
        mapping[value] = len(words)
        words.append(value)


def label_value(mappings, tag, row):
    if tag == "LEMMAS":
        return mappings._gen_lemma_rule(row[1], row[2], mappings._lr_allow_copy)
    return row[TAG_FIELDS[tag]]


def expand_mappings(base, sentences, active_tags, feats_variants, limit, min_form_count):
    result = deepcopy(base)
    if result._lr_allow_copy is None:
        raise ValueError("Expected a trained lemma-rule mapping")
    forms = result.factors[result.FORMS]
    counts = Counter(row[1] for sent in sentences for row in sent.words[:limit])
    for form, n in sorted(counts.items()):
        if n >= min_form_count:
            append_value(forms.words, forms.words_map, form)
        for char in form:
            append_value(forms.alphabet, forms.alphabet_map, char)
    stats = defaultdict(Counter)
    for sent in sentences:
        if sent.variant not in result._variant_map:
            result._variant_map[sent.variant] = len(result._variant_map)
        stats[sent.variant]["sentences"] += 1
        for row in sent.words[:limit]:
            stats[sent.variant]["tokens"] += 1
            for tag in active_tags:
                if eligible(tag, row, sent.variant, active_tags, feats_variants):
                    f = result.factors[result.FACTORS_MAP[tag]]
                    append_value(f.words, f.words_map, label_value(result, tag, row))
                    stats[sent.variant][tag] += 1
    # Invariant: all original IDs and their order must remain identical.
    for old, new in zip(base.factors, result.factors):
        if new.words[:len(old.words)] != old.words or any(new.words_map[k] != v for k,v in old.words_map.items()):
            raise RuntimeError("Original vocabulary IDs changed")
        if old.characters and (new.alphabet[:len(old.alphabet)] != old.alphabet or
                               any(new.alphabet_map[k] != v for k,v in old.alphabet_map.items())):
            raise RuntimeError("Original character IDs changed")
    if any(result._variant_map[k] != v for k,v in base._variant_map.items()):
        raise RuntimeError("Original variant IDs changed")
    return result, {name: dict(counter) for name, counter in stats.items()}


def check_alignment(data, sentences, limit=None):
    if len(data.sentence_lens) != len(sentences):
        raise ValueError("Dataset loader changed sentence count")
    forms = data.factors[data.FORMS]
    for i, sentence in enumerate(sentences):
        raw = sentence.words[:limit]
        if int(data.sentence_lens[i]) != len(raw):
            raise ValueError(f"Sentence {i+1}: loader length mismatch")
        if list(forms.strings[i][int(forms.with_root):]) != [r[1] for r in raw]:
            raise ValueError(f"Sentence {i+1}: loader FORM mismatch")
        if data._variants[i] != data._variant_map[sentence.variant]:
            raise ValueError(f"Sentence {i+1}: loader variant mismatch")


def mask_targets(data, sentences, active_tags, feats_variants, original_tags, limit):
    check_alignment(data, sentences, limit)
    counts = defaultdict(Counter)
    for i, sentence in enumerate(sentences):
        for tag in original_tags:
            factor = data.factors[data.FACTORS_MAP[tag]]
            unk = factor.words_map["<unk>"]
            for j, row in enumerate(sentence.words[:limit], int(factor.with_root)):
                if not eligible(tag, row, sentence.variant, active_tags, feats_variants):
                    factor.word_ids[i][j] = unk
                else:
                    value = label_value(data, tag, row)
                    expected = factor.words_map[value]
                    if expected == unk or factor.word_ids[i][j] != expected:
                        raise ValueError(f"Incorrect target in sentence {i+1}, token {j+1}, {tag}")
                    counts[sentence.variant][tag] += 1
    return counts


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--train", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--embedding", type=Path, help="Defaults to TRAIN.conllu.npz")
    p.add_argument("--variant", help="Override all sentence variants (normally use # variant comments)")
    p.add_argument("--objective", choices=OBJECTIVES, default="legacy")
    p.add_argument("--upos-weight", type=float, default=1.0,
                   help="Scale UPOS training loss (default: 1.0)")
    p.add_argument("--feats-variants", help="Comma-separated variants with reliable UD FEATS; default: existing base variants. Explicit MSDFeatTrain markers take precedence.")
    p.add_argument("--require-feats-variants", default="", help="Fail if any listed variant has no supervised FEATS")
    p.add_argument("--variant-init", default="auto", help="auto (Ruthenian if present, else mean), mean, or existing variant")
    p.add_argument("--epochs", default="1:1e-4")
    p.add_argument("--batch_size", "--batch-size", type=int, default=16)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--min-form-count", type=int, default=2)
    p.add_argument("--log-every", type=int, default=10)
    p.add_argument("--save-initial", action="store_true", help="Store restored pre-training baseline in OUTPUT/initial")
    p.add_argument("--verify-only", action="store_true", help="Build graph and verify checkpoint restoration; do not train/save")
    return p


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def main(argv=None):
    cli = parser().parse_args(argv)
    if not np.isfinite(cli.upos_weight) or cli.upos_weight <= 0:
        raise ValueError("--upos-weight must be a positive finite number")
    schedule = epoch_schedule(cli.epochs)
    if min(cli.batch_size, cli.min_form_count, cli.log_every) < 1:
        raise ValueError("Batch size, form count and log frequency must be positive")
    if cli.output.resolve() == cli.base.resolve():
        raise ValueError("Never overwrite the pretrained model")
    if not cli.verify_only and cli.output.exists() and any(cli.output.iterdir()):
        raise FileExistsError(f"Choose an empty/new model directory: {cli.output}")
    options = read_options(cli.base)
    tags = tags_from_options(options)
    active_tags = [tag for tag in tags if tag in OBJECTIVES[cli.objective]]
    if set(OBJECTIVES[cli.objective]) - set(tags):
        raise ValueError("The original checkpoint lacks heads requested by this objective")
    tf = tf1()
    from udpipe2_dataset import UDPipe2Dataset as Dataset
    np.random.seed(cli.seed)
    base = Dataset.load_mappings(str(cli.base / "mappings.pickle"))
    old_variants = dict(base._variant_map)
    feat_variants = set(old_variants) if cli.feats_variants is None else csv_set(cli.feats_variants)
    # Explicit converter masks override the default trust policy per token.
    archive = cli.embedding or Path(str(cli.train) + ".npz")
    sentences = read_corpus(cli.train, override_variant=cli.variant)
    validate_embeddings(archive, sentences, base.embeddings_size)
    limit = options.get("max_sentence_len") or None
    extended, stats = expand_mappings(base, sentences, active_tags, feat_variants, limit, cli.min_form_count)
    for name in ("FORMS", *tags):
        idx = base.FACTORS_MAP[name]
        print(f"{name}: {len(base.factors[idx].words)} -> {len(extended.factors[idx].words)}", flush=True)
    print("Variants:", extended._variant_map, flush=True)
    print("Supervision (effective tokens per variant):", json.dumps(stats, ensure_ascii=False, indent=2), flush=True)
    for tag in ("UPOS", "LEMMAS"):
        if tag in active_tags and not sum(s.get(tag, 0) for s in stats.values()):
            raise ValueError(f"No supervised {tag} tokens")
    if cli.objective == "feats" and not sum(s.get("FEATS", 0) for s in stats.values()):
        raise ValueError("FEATS objective requested but no annotated FEATS tokens found")
    for v in csv_set(cli.require_feats_variants):
        if not stats.get(v, {}).get("FEATS", 0):
            raise ValueError(f"Required variant {v!r} has no eligible FEATS tokens")
    for v, s in stats.items():
        for tag in active_tags:
            if not s.get(tag, 0):
                print(f"WARNING: {v}: no supervised {tag} tokens", flush=True)
    data = Dataset(path=str(cli.train), embeddings=[str(archive)], train=extended,
                   shuffle_batches=True, override_variant=cli.variant, max_sentence_len=limit)
    actual = mask_targets(data, sentences, active_tags, feat_variants, tags, limit)
    for v, s in stats.items():
        for tag in active_tags:
            if actual[v][tag] != s.get(tag, 0):
                raise RuntimeError(f"Supervision count changed during loading: {v}/{tag}")
    # Keep every original head in the original order; disable only its LOSS.
    saved = dict(options, tags=",".join(tags), parse=0, predict=False,
                 dev=[], test=[], train=str(cli.train), model=str(cli.output),
                 batch_size=cli.batch_size, seed=cli.seed, epochs=cli.epochs,
                  upos_weight=cli.upos_weight,
                 min_epoch_batches=1, adaptation_objective=cli.objective,
                 supervised_tags=active_tags, adaptation_counts=stats,
                 feats_variants=sorted(feat_variants), base_variants=old_variants)
    args = argparse.Namespace(**dict(saved, tags=tags, log_every=cli.log_every))
    print(f"Training dataset: {len(data.sentence_lens):,} sentences, {sum(data.sentence_lens):,} tokens; embedding dim={data.embeddings_size}", flush=True)
    network = get_network_class()(threads=args.threads, seed=args.seed)
    try:
        network.construct(args, data, [], [], predict_only=False)
        restoration = restore_pretrained(network, cli.base / "weights", args, old_variants, cli.variant_init)
        if cli.verify_only:
            print("GRAPH AND CHECKPOINT VERIFICATION OK (no training or saving)", flush=True)
            return
        cli.output.mkdir(parents=True, exist_ok=True)
        data.save_mappings(str(cli.output / "mappings.pickle"))
        write_json(cli.output / "options.json", saved)
        with network.session.graph.as_default():
            saver = tf.train.Saver(var_list=tf.trainable_variables(), max_to_keep=1)
        if cli.save_initial:
            initial = cli.output / "initial"
            initial.mkdir()
            data.save_mappings(str(initial / "mappings.pickle"))
            write_json(initial / "options.json", saved)
            with network.session.graph.as_default():
                initial_saver = tf.train.Saver(var_list=tf.trainable_variables(), max_to_keep=1)
            save_model_weights(network, initial, initial_saver)
        history = {"restoration": restoration, "epochs": []}
        for epoch, lr in enumerate(schedule, 1):
            start = time.monotonic()
            print(f"Epoch {epoch}/{len(schedule)}, learning rate={lr:g}", flush=True)
            row = network.train_epoch(data, lr, args)
            row.update(epoch=epoch, learning_rate=lr, minutes=(time.monotonic()-start)/60)
            save_model_weights(network, cli.output, saver)
            history["epochs"].append(row)
            write_json(cli.output / "training-history.json", history)
            print(f"Epoch {epoch} saved in {row['minutes']:.2f} min; mean batch loss={row['mean_batch_loss']:.4f}", flush=True)
        print(f"ADAPTATION COMPLETE: {cli.output}", flush=True)
    finally:
        network.session.close()


if __name__ == "__main__":
    main()

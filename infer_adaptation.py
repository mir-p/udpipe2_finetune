"""Tag a pretokenized CoNLL-U file with a saved UDPipe2 adaptation model.

The same contextual embeddings used by UDPipe2 must be supplied, normally as
INPUT.conllu.npz. The Colab workflow handles their generation/caching.
Prediction fills LEMMA, UPOS, FEATS and optionally XPOS; it does not parse.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path
import tempfile

import numpy as np

from train_adaptation import check_alignment, read_options, tags_from_options
from udpipe2_adaptation import (
    TAG_FIELDS, WORD_ID, batch_feeds, get_network_class, prediction_ops,
    read_corpus, tf1, validate_embeddings,
)


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--variant", help="Existing variant to use for all sentences; otherwise read # variant per sentence")
    p.add_argument("--embedding", type=Path, help="Defaults to INPUT.conllu.npz")
    p.add_argument("--batch_size", "--batch-size", type=int, default=16)
    p.add_argument("--all-heads", action="store_true", help="Include retained but unsupervised tag heads")
    p.add_argument("--overwrite", action="store_true", help="Replace an existing prediction file")
    return p


def write_predictions(path, sentences, predictions, mappings, emitted):
    """Preserve FORM, sentence boundaries, nonword records and non-gold MISC."""
    if len(predictions) != len(sentences):
        raise ValueError("Prediction sentence count mismatch")
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=".pred-", suffix=".conllu", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as out:
            for sent, pred in zip(sentences, predictions):
                # If variant was overridden, rewrite any variant comment and
                # insert the actual model variant when none existed.
                out.write(f"# variant = {sent.variant}\n")
                for line in sent.lines:
                    if line.startswith("#"):
                        from udpipe2_adaptation import VARIANT
                        if not VARIANT.fullmatch(line):
                            out.write(line + "\n")
                        continue
                    row = line.split("\t")
                    if WORD_ID.fullmatch(row[0]):
                        i = int(row[0]) - 1
                        if i >= len(sent.words):
                            raise ValueError("Token prediction alignment mismatch")
                        row[2:9] = ["_"] * 7
                        for tag in emitted:
                            if tag not in pred:
                                continue
                            factor = mappings.factors[mappings.FACTORS_MAP[tag]]
                            value = factor.words[int(pred[tag][i])]
                            if tag == "LEMMAS":
                                value = mappings._apply_lemma_rule(row[1], value)
                            row[TAG_FIELDS[tag]] = value or "_"
                        # These are gold supervision markers, not model output.
                        misc = [part for part in row[9].split("|")
                                if not part.startswith(("MSDFeatTrain=", "MSDFeatStatus="))]
                        row[9] = "|".join(misc) or "_"
                    else:
                        # Preserve MWT FORM and spacing, but not gold empty-node
                        # morphological or dependency labels.
                        row[2:9] = ["_"] * 7
                    out.write("\t".join(row) + "\n")
                out.write("\n")
        os.replace(temp, path)
    except BaseException:
        Path(temp).unlink(missing_ok=True)
        raise


def main(argv=None):
    cli = parser().parse_args(argv)
    if cli.batch_size < 1:
        raise ValueError("Batch size must be positive")
    if cli.input.resolve() == cli.output.resolve():
        raise ValueError("Input and output must be distinct files")
    if cli.output.exists() and not cli.overwrite:
        raise FileExistsError(f"Prediction already exists: {cli.output}; use --overwrite")
    options = read_options(cli.model)
    tags = tags_from_options(options)
    emitted = tags if cli.all_heads else options.get("supervised_tags", tags)
    emitted = list(emitted.split(",") if isinstance(emitted, str) else emitted)
    if set(emitted) - set(tags):
        raise ValueError("Saved objective refers to unknown tag heads")
    tf = tf1()
    from udpipe2_dataset import UDPipe2Dataset as Dataset
    mappings = Dataset.load_mappings(str(cli.model / "mappings.pickle"))
    sentences = read_corpus(cli.input, override_variant=cli.variant)
    unknown = {sent.variant for sent in sentences} - set(mappings._variant_map)
    if unknown:
        raise ValueError(f"Unknown variant(s): {sorted(unknown)}; available: {sorted(mappings._variant_map)}")
    archive = cli.embedding or Path(str(cli.input) + ".npz")
    validate_embeddings(archive, sentences, mappings.embeddings_size)
    # Do not silently drop words from long inference sentences.
    data = Dataset(path=str(cli.input), embeddings=[str(archive)], train=mappings,
                   shuffle_batches=False, override_variant=cli.variant, max_sentence_len=None)
    check_alignment(data, sentences)
    args = argparse.Namespace(**dict(options, tags=tags, supervised_tags=emitted,
                    parse=0, predict=True, model=str(cli.model), dev=[], test=[],
                    batch_size=cli.batch_size, min_epoch_batches=1))
    # Some upstream revisions do not expose logits in predict_only mode;
    # reconstruct the same training graph in that case, without executing any
    # loss, optimizer, or metric operations.
    cls = get_network_class()
    network = cls(threads=args.threads, seed=args.seed)
    try:
        network.construct(args, data, [], [], predict_only=True)
        if not set(emitted).issubset(network._adapt_logits):
            network.session.close()
            network = cls(threads=args.threads, seed=args.seed)
            network.construct(args, data, [], [], predict_only=False)
        with network.session.graph.as_default():
            vars_ = tf.trainable_variables()
            reader = tf.train.load_checkpoint(str(cli.model / "weights"))
            shapes = reader.get_variable_to_shape_map()
            for v in vars_:
                name = v.name.split(":")[0]
                if name not in shapes or tuple(shapes[name]) != tuple(v.shape.as_list()):
                    raise ValueError(f"Checkpoint graph mismatch: {name}")
            tf.train.Saver(var_list=vars_).restore(network.session, str(cli.model / "weights"))
        ops = prediction_ops(network, mappings, emitted)
        cursor = 0
        predictions = []
        counts = options.get("adaptation_counts", {})
        original_variants = options.get("base_variants", {})
        while not data.epoch_finished():
            batch = data.next_batch(cli.batch_size)
            ids = network.session.run(ops, batch_feeds(network, data, batch, training=False))
            for i, length in enumerate(batch[0]):
                length = int(length)
                sent = sentences[cursor]
                if length != len(sent.words):
                    raise ValueError(f"Prediction length mismatch at sentence {cursor+1}")
                row = {}
                for tag, values in ids.items():
                    factor = mappings.factors[mappings.FACTORS_MAP[tag]]
                    offset = int(factor.with_root)
                    if values.ndim != 2 or values.shape[1] < length + offset:
                        raise ValueError(f"Unexpected prediction tensor for {tag}: {values.shape}")
                    if (not cli.all_heads and sent.variant not in original_variants
                        and sent.variant in counts and not counts[sent.variant].get(tag, 0)):
                        continue
                    row[tag] = np.asarray(values[i, offset:offset+length])
                predictions.append(row)
                cursor += 1
            if len(predictions) % max(cli.batch_size * 10, 1) == 0:
                print(f"Tagged {cursor}/{len(sentences)} sentences", flush=True)
        if cursor != len(sentences):
            raise RuntimeError("Not every sentence was predicted")
        write_predictions(cli.output, sentences, predictions, mappings, emitted)
        print(f"Tagged {cursor} sentences -> {cli.output}", flush=True)
    finally:
        network.session.close()


if __name__ == "__main__":
    main()

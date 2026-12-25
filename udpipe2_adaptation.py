"""Checkpoint-compatible adapter for the ufal/udpipe udpipe-2 branch.

Use beside the *unmodified* upstream udpipe2.py and udpipe2_dataset.py.
The upstream graph construction (and therefore tensor names) is retained.
A checked, in-memory transform replaces the TF1-only optimizer/logging
and installs supervision masks; no upstream file is rewritten.

Upstream UDPipe is MPL 2.0: https://github.com/ufal/udpipe/tree/udpipe-2
Keep the upstream license and notices when redistributing its source.
"""
from __future__ import annotations

import ast
import importlib
import inspect
import os
import re
import textwrap
from pathlib import Path
from dataclasses import dataclass

import numpy as np

os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
os.environ.setdefault("TF_FORCE_GPU_ALLOW_GROWTH", "true")

TAG_FIELDS = {"UPOS": 3, "XPOS": 4, "FEATS": 5, "LEMMAS": 2}
OBJECTIVES = {
    "legacy": ("UPOS", "XPOS", "FEATS", "LEMMAS"),
    "feats": ("UPOS", "FEATS", "LEMMAS"),
    "upos_lemma": ("UPOS", "LEMMAS"),
}
WORD_ID = re.compile(r"[1-9]\d*\Z")
EXTRA_ID = re.compile(r"(?:[1-9]\d*-[1-9]\d*|\d+\.[1-9]\d*)\Z")
VARIANT = re.compile(r"^#\s*variant\s*=\s*(\S+)\s*$")
_NETWORK_CLASS = None
_TF = None


def tf1():
    global _TF
    if _TF is None:
        import tensorflow.compat.v1 as tf
        # The network and optimizer are TF1-style graphs, not eager models.
        tf.disable_eager_execution()
        _TF = tf
    return _TF


@dataclass
class Sentence:
    lines: list[str]
    words: list[list[str]]
    variant: str


def read_corpus(path, *, override_variant=None, require_variant=True):
    """Read the actual loader's integer-ID sequence, retaining other lines."""
    path = Path(path)
    sentences = []
    lines, words, variant = [], [], None

    def finish(n):
        nonlocal lines, words, variant
        if not lines:
            return
        if not words:
            raise ValueError(f"{path}:{n}: blank/comment-only sentence block")
        v = override_variant if override_variant is not None else variant
        if require_variant and not v:
            raise ValueError(f"{path}:{n}: missing # variant; label each sentence or use --variant")
        sentences.append(Sentence(lines, words, v or ""))
        lines, words, variant = [], [], None

    n = 0
    with path.open(encoding="utf-8") as src:
        for n, line in enumerate(src, 1):
            line = line.rstrip("\r\n")
            if not line:
                finish(n)
                continue
            if line.startswith("\ufeff"):
                raise ValueError(f"{path}:{n}: UTF-8 BOM; remove it before loading UDPipe")
            if not line.strip():
                raise ValueError(f"{path}:{n}: whitespace-only separator; use an empty line")
            if line.startswith("#"):
                match = VARIANT.fullmatch(line)
                if match:
                    if words or (variant and variant != match[1]):
                        raise ValueError(f"{path}:{n}: misplaced/conflicting variant")
                    variant = match[1]
                lines.append(line)
                continue
            row = line.split("\t")
            if len(row) != 10:
                raise ValueError(f"{path}:{n}: expected 10 columns, got {len(row)}")
            if WORD_ID.fullmatch(row[0]):
                if int(row[0]) != len(words) + 1 or not row[1]:
                    raise ValueError(f"{path}:{n}: missing FORM or nonconsecutive token ID")
                words.append(row)
            elif not EXTRA_ID.fullmatch(row[0]):
                raise ValueError(f"{path}:{n}: invalid token ID {row[0]!r}")
            lines.append(line)
    finish(n+1)
    if not sentences:
        raise ValueError(f"No nonempty sentences in {path}")
    return sentences


def validate_embeddings(path, sentences, dimension):
    """One finite floating-point array per original sentence, in archive order."""
    path = Path(path)
    if dimension <= 0:
        raise ValueError("This adapter requires a contextual-embedding checkpoint")
    with np.load(path, allow_pickle=False) as data:
        if len(data.files) != len(sentences) or len(set(data.files)) != len(data.files):
            raise ValueError(f"{path}: expected {len(sentences)} uniquely keyed arrays; found {len(data.files)}")
        for i, (key, sentence) in enumerate(zip(data.files, sentences), 1):
            a = data[key]
            if a.shape != (len(sentence.words), dimension):
                raise ValueError(f"{path}: sentence {i} has array {a.shape}, expected {(len(sentence.words), dimension)}")
            if not np.issubdtype(a.dtype, np.floating) or not np.isfinite(a).all():
                raise ValueError(f"{path}: invalid/nonfinite array {key}")


def eligible(tag, row, variant, active_tags, feats_variants):
    """Missing label policy. Genuine empty FEATS are distinct from unknown FEATS."""
    if tag not in active_tags:
        return False
    value = row[TAG_FIELDS[tag]]
    if tag == "FEATS":
        flags = [x.split("=", 1)[1] for x in row[9].split("|")
                 if x.startswith("MSDFeatTrain=")]
        if len(flags) > 1 or (flags and flags[0] not in {"Yes", "No"}):
            raise ValueError(f"Invalid converter mask: {row[9]}")
        if flags:
            if flags[0] == "Yes" and not value:
                raise ValueError("FEATS eligibility Yes but empty column (use _ for genuine empty)")
            return flags[0] == "Yes"
        # Only known annotation schemes can supervise a true '_' bundle.
        return variant in feats_variants and bool(value)
    return value not in {"", "_", "<pad>", "<unk>", "<root>"}


def _masked_weights(weights, labels, tag, args, train):
    """The trainer replaces missing/ineligible targets by the existing <unk> ID."""
    tf = tf1()
    weights = tf.cast(weights, tf.float32)
    if tag not in getattr(args, "supervised_tags", args.tags):
        return tf.zeros_like(weights)
    unknown_id = train.factors[train.FACTORS_MAP[tag]].words_map["<unk>"]
    weights = weights * tf.cast(tf.not_equal(labels, unknown_id), weights.dtype)
    if tag == "UPOS":
        weights = weights * float(getattr(args, "upos_weight", 1.0))
    return weights


def _capture_logits(network, tag, tensor):
    network._adapt_logits[tag] = tensor
    return tensor


def patch_construct(source):
    """Transform the upstream construct method, failing on a changed contract.

    Operates on a method source string, not a whole file. The two tag-loss
    branches (with and without label smoothing) must both be recognized.
    The actual logits are captured from their original loss inputs so inference
    does not depend on fragile hard-coded graph operation names.
    """
    source = textwrap.dedent(source)
    optimizer = "tf.contrib.opt.LazyAdamOptimizer"
    count = source.count(optimizer)
    if count < 1:
        raise RuntimeError("Unrecognized upstream optimizer; expected the original udpipe-2 construct")
    source = source.replace(optimizer, "tf.train.AdamOptimizer")
    summary = re.search(r"(?m)^( +)summary_writer = tf\.contrib\.summary\.create_file_writer\(", source)
    if not summary:
        raise RuntimeError("Unrecognized upstream summary block; use the expected original udpipe-2 revision")
    # In the compatible source this is the last block of construct().
    # Retain exactly the upstream graph, saver and optimizer above it.
    indent = summary[1]
    source = source[:summary.start()] + "\n".join(
        indent + line for line in [
            "self.training_summaries = [loss]",
            "self.summary_writers_close = []",
            "self.session.run(tf.global_variables_initializer())",
        ]) + "\n"

    tree = ast.parse(source)
    class MaskTagLosses(ast.NodeTransformer):
        def __init__(self):
            self.in_tag_loop = 0
            self.count = 0
        def visit_For(self, node):
            is_tag = (isinstance(node.target, ast.Name) and node.target.id == "tag"
                      and isinstance(node.iter, ast.Attribute)
                      and isinstance(node.iter.value, ast.Name)
                      and node.iter.value.id == "args" and node.iter.attr == "tags")
            if is_tag:
                self.in_tag_loop += 1
            node = self.generic_visit(node)
            if is_tag:
                self.in_tag_loop -= 1
            return node
        def visit_Call(self, node):
            node = self.generic_visit(node)
            if not self.in_tag_loop:
                return node
            if not isinstance(node.func, ast.Attribute) or node.func.attr not in {
                "softmax_cross_entropy", "sparse_softmax_cross_entropy"
            }:
                return node
            if not isinstance(node.func.value, ast.Attribute) or node.func.value.attr != "losses":
                return node
            kw = next((kw for kw in node.keywords if kw.arg == "weights"), None)
            if kw is None:
                raise RuntimeError("Unknown upstream tag loss signature: no weights keyword")
            # Preserve the exact weights (sequence padding mask) and additionally
            # mask missing annotations. All heads retain their graph names.
            old_weights = kw.value
            kw.value = ast.Call(func=ast.Name(id="_adapt_masked_weights", ctx=ast.Load()),
                args=[old_weights, ast.parse("self.tags[tag]", mode="eval").body,
                      ast.Name(id="tag", ctx=ast.Load()), ast.Name(id="args", ctx=ast.Load()),
                      ast.Name(id="train", ctx=ast.Load())], keywords=[])
            logits = next((kw for kw in node.keywords if kw.arg == "logits"), None)
            if logits is not None:
                old_logits = logits.value
            elif len(node.args) >= 2:
                old_logits = node.args[1]
            else:
                raise RuntimeError("Unknown upstream tag loss signature: no logits")
            capture = ast.Call(func=ast.Name(id="_adapt_capture_logits", ctx=ast.Load()),
                args=[ast.Name(id="self", ctx=ast.Load()), ast.Name(id="tag", ctx=ast.Load()), old_logits],
                keywords=[])
            if logits is not None:
                logits.value = capture
            else:
                node.args[1] = capture
            self.count += 1
            return node

    transform = MaskTagLosses()
    tree = transform.visit(tree)
    if transform.count != 2:
        raise RuntimeError(f"Expected two tag-loss branches, found {transform.count}. "
                           "Do not train until the upstream adapter is reviewed.")
    tree = ast.fix_missing_locations(tree)
    return tree


def get_network_class():
    """Import the original UDPipe graph and return the compatible subclass."""
    global _NETWORK_CLASS
    if _NETWORK_CLASS is not None:
        return _NETWORK_CLASS
    tf = tf1()
    upstream = importlib.import_module("udpipe2")
    candidates = [cls for cls in vars(upstream).values()
                  if inspect.isclass(cls) and cls.__module__ == upstream.__name__
                  and "construct" in cls.__dict__ and "train_epoch" in cls.__dict__]
    if len(candidates) != 1:
        raise RuntimeError(f"Expected one UDPipe network class; found {candidates}")
    original = candidates[0]
    source = inspect.getsource(original.construct)
    tree = patch_construct(source)
    namespace = dict(vars(upstream))
    # Original source selects tensorflow.compat.v1 on TF2; ensure that graph API
    # is also used here (including legacy RNN and dense layers).
    namespace.update(tf=tf, _adapt_masked_weights=_masked_weights,
                     _adapt_capture_logits=_capture_logits)
    exec(compile(tree, inspect.getsourcefile(original.construct) or "<upstream>", "exec"),
         namespace)
    construct = namespace["construct"]

    class AdaptedUDPipe2(original):
        def construct(self, args, train, devs, tests, predict_only):
            self._adapt_logits = {}
            construct(self, args, train, devs, tests, predict_only)
            if not hasattr(self, "saver"):
                raise RuntimeError("Upstream graph saver was not constructed")
            if not predict_only and set(self._adapt_logits) != set(args.tags):
                raise RuntimeError("Not every tagging head has a captured loss/logit")
            if not predict_only and not hasattr(self, "training"):
                raise RuntimeError("Upstream optimizer was not constructed")

        def train_epoch(self, train, learning_rate, args):
            """Exactly one complete pass over the already shuffled dataset."""
            n, tokens, total = 0, 0, 0.0
            while not train.epoch_finished():
                batch = train.next_batch(args.batch_size)
                feeds = batch_feeds(self, train, batch, training=True,
                                    learning_rate=learning_rate, args=args)
                _, losses = self.session.run([self.training, self.training_summaries], feeds)
                loss = float(losses[0])
                if not np.isfinite(loss):
                    raise FloatingPointError(f"Nonfinite loss at batch {n}")
                tokens += int(sum(batch[0]))
                total += loss
                if n % getattr(args, "log_every", 10) == 0:
                    print(f"Batch {n}: loss={loss:.4f}", flush=True)
                n += 1
            if not n:
                raise RuntimeError("No training batches executed")
            return {"batches": n, "tokens": tokens, "mean_batch_loss": total/n}

    _NETWORK_CLASS = AdaptedUDPipe2
    return _NETWORK_CLASS


def __getattr__(name):
    # Backward compatibility: from udpipe2_adaptation import UDPipe2
    if name == "UDPipe2":
        return get_network_class()
    raise AttributeError(name)


def batch_feeds(network, data, batch, *, training, learning_rate=None, args=None):
    lens, ids, char_ids, char_seqs, char_lens = batch
    forms = ids[data.FORMS]
    chars = char_seqs[data.FORMS]
    if training and args.word_dropout:
        mask = np.random.random(forms.shape) < args.word_dropout
        forms = np.where(mask, data.factors[data.FORMS].words_map["<unk>"], forms)
    if training and args.char_dropout:
        mask = np.random.random(chars.shape) < args.char_dropout
        chars = np.where(mask, data.factors[data.FORMS].alphabet_map["<unk>"], chars)
    feeds = {
        network.is_training: training, network.sentence_lens: lens,
        network.charseqs: chars, network.charseq_lens: char_lens[data.FORMS],
        network.word_ids: forms, network.charseq_ids: char_ids[data.FORMS],
    }
    if data.variants > 1:
        feeds[network.variants] = ids[data.VARIANT]
    if data.embeddings_size:
        embeds = ids[data.EMBEDDINGS]
        if training and args.word_dropout:
            keep = np.random.random((*embeds.shape[:2], 1)) >= args.word_dropout
            embeds = embeds * keep
        feeds[network.embeddings] = embeds
    if training:
        feeds[network.learning_rate] = learning_rate
        for tag in args.tags:
            feeds[network.tags[tag]] = ids[data.FACTORS_MAP[tag]]
        # Parser is intentionally not trained by the provided driver.
    return feeds


def prediction_ops(network, mappings, tags):
    """GPU-side argmax of the original logits, excluding reserved classes."""
    tf = tf1()
    result = {}
    with network.session.graph.as_default():
        for tag in tags:
            if tag not in network._adapt_logits:
                raise RuntimeError(f"Missing logits for {tag}; inspect upstream graph")
            words = mappings.factors[mappings.FACTORS_MAP[tag]].words
            valid = [i for i, word in enumerate(words) if word not in {"<pad>", "<unk>", "<root>"}]
            if not valid:
                raise ValueError(f"No usable classes for {tag}")
            tensor = network._adapt_logits[tag]
            if tensor.shape.rank != 3:
                raise ValueError(f"Expected rank-3 logits for {tag}, got {tensor.shape}")
            if valid == list(range(valid[0], len(words))):
                result[tag] = tf.argmax(tensor[..., valid[0]:], axis=-1, output_type=tf.int32) + valid[0]
            else:
                indices = tf.constant(valid, tf.int32)
                result[tag] = tf.gather(indices, tf.argmax(tf.gather(tensor, indices, axis=-1),
                                                            axis=-1, output_type=tf.int32))
    return result


def classifier_axes(tags, tag_layers):
    """Expected padded output tensors of the legacy sequential dense tag heads."""
    axes = {"word_embeddings": 0, "character_embeddings": 0, "variant_embeddings": 0}
    for i, tag in enumerate(tags):
        idx = i * (tag_layers + 1) + tag_layers
        name = "dense" if idx == 0 else f"dense_{idx}"
        axes[f"{name}/kernel"] = 1
        axes[f"{name}/bias"] = 0
    return axes


def restore_pretrained(network, checkpoint, args, old_variants, variant_init="auto"):
    """Restore every target tensor exactly; extend only vocabulary dimensions."""
    tf = tf1()
    reader = tf.train.load_checkpoint(str(checkpoint))
    old_shapes = reader.get_variable_to_shape_map()
    axes = classifier_axes(args.tags, args.tag_layers)
    unchanged, expanded, used = 0, 0, set()
    sess = network.session
    with sess.graph.as_default():
        for var in tf.trainable_variables():
            name = var.name.split(":")[0]
            if name not in old_shapes:
                raise ValueError(f"New architecture tensor absent from checkpoint: {name}")
            old = reader.get_tensor(name)
            shape = tuple(var.shape.as_list())
            if old.shape == shape:
                value = old
                unchanged += 1
            else:
                if name not in axes or len(shape) != old.ndim:
                    raise ValueError(f"Unexpected tensor resize: {name} {old.shape} -> {shape}")
                axis = axes[name]
                if any((shape[i] < n if i == axis else shape[i] != n)
                       for i, n in enumerate(old.shape)):
                    raise ValueError(f"Incompatible tensor resize: {name} {old.shape} -> {shape}")
                value = sess.run(var)
                prefix = tuple(slice(0, n) for n in old.shape)
                value[prefix] = old
                if name == "variant_embeddings":
                    chosen = "orv_ruthenian" if variant_init == "auto" and "orv_ruthenian" in old_variants else variant_init
                    if chosen in {"auto", "mean"}:
                        value[old.shape[0]:] = old.mean(axis=0)
                    elif chosen in old_variants:
                        value[old.shape[0]:] = old[old_variants[chosen]]
                    else:
                        raise ValueError(f"Unknown variant initializer: {chosen}")
                expanded += 1
                print(f"Expanded {name}: {old.shape} -> {shape}", flush=True)
            sess.run(var.assign(value))
            actual = sess.run(var)
            if not np.array_equal(actual[tuple(slice(0, n) for n in old.shape)], old):
                raise RuntimeError(f"Exact checkpoint restoration verification failed: {name}")
            used.add(name)
    if not used:
        raise RuntimeError("No checkpoint tensors restored")
    print(f"CHECKPOINT RESTORATION SUCCESSFUL: {unchanged} unchanged, {expanded} expanded", flush=True)
    print("Omitted checkpoint tensors:", sorted(set(old_shapes) - used), flush=True)
    return {"unchanged": unchanged, "expanded": expanded}


def save_model_weights(network, output, saver=None):
    tf = tf1()
    with network.session.graph.as_default():
        saver = saver or network.saver
        saver.save(network.session, str(Path(output) / "weights"), write_meta_graph=False)


if __name__ == "__main__":
    print("Validating original upstream construct and legacy APIs...")
    get_network_class()
    print("Backend source adapter: OK. Real graph/checkpoint validation is performed during training.")

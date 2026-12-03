"""Offline regression tests for scholar_title.deep.

The optional local-checkpoint tests run with DEEP_PRETRAINED_SMOKE=1.
"""

import json
import os

import numpy as np
import pytest
import torch
from tokenizers import Tokenizer
from tokenizers.models import WordPiece
from tokenizers.pre_tokenizers import Whitespace
from tokenizers.processors import TemplateProcessing
from transformers import BertConfig, BertModel, PreTrainedTokenizerFast

from scholar_title import deep


VOCAB = [
    "[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "graph", "search",
    "paper", "learning", "language", "model", "index", "retrieval", "study",
]


@pytest.fixture(scope="module", autouse=True)
def small_cpu_workloads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def tokenizer():
    vocab = {word: i for i, word in enumerate(VOCAB)}
    backend = Tokenizer(WordPiece(vocab=vocab, unk_token="[UNK]"))
    backend.pre_tokenizer = Whitespace()
    backend.post_processor = TemplateProcessing(
        single="[CLS] $A [SEP]",
        special_tokens=[("[CLS]", vocab["[CLS]"]), ("[SEP]", vocab["[SEP]"])],
    )
    return PreTrainedTokenizerFast(
        tokenizer_object=backend,
        pad_token="[PAD]",
        unk_token="[UNK]",
        cls_token="[CLS]",
        sep_token="[SEP]",
        mask_token="[MASK]",
        model_max_length=32,
    )


def tiny_encoder(layers=2):
    config = BertConfig(
        vocab_size=len(VOCAB),
        hidden_size=16,
        num_hidden_layers=layers,
        num_attention_heads=2,
        intermediate_size=24,
        max_position_embeddings=32,
        hidden_dropout_prob=0.1,
        attention_probs_dropout_prob=0.1,
    )
    return BertModel(config, add_pooling_layer=False)


def test_pooling_masks_and_empty_title_fallback():
    hidden = torch.tensor([
        [[500., 501.], [2., 8.], [4., 12.], [600., 601.], [700., 701.]],
        [[11., 13.], [999., 999.], [999., 999.], [999., 999.], [999., 999.]],
    ])
    attention = torch.tensor([[1, 1, 1, 1, 0], [1, 1, 0, 0, 0]])
    # Mark the padding positions as ordinary on purpose to test both masks.
    special = torch.tensor([[1, 0, 0, 1, 0], [1, 1, 0, 0, 0]])
    torch.testing.assert_close(
        deep.pool(hidden, attention, special, "mean"),
        torch.tensor([[3., 10.], [11., 13.]]),
    )
    torch.testing.assert_close(deep.pool(hidden, attention, special, "cls"), hidden[:, 0])


def test_all_twelve_layers_match_bert_hidden_states_and_padding(tokenizer):
    deep.seed_all(321)
    encoder = tiny_encoder(12).eval()
    titles = ["graph search", "paper", "", "learning language model index retrieval study"]
    layers = tuple(range(1, 13))
    actual = deep.extract(encoder, tokenizer, titles, layers=layers, length=6, batch=4)
    solo = deep.extract(encoder, tokenizer, titles, layers=layers, length=6, batch=1)
    assert set(actual) == {(i, m) for i in layers for m in ("cls", "mean")}

    tokens, special = deep.batch_tokens(tokenizer, titles, 6, "cpu")
    assert tokens["input_ids"].shape == (4, 6)
    assert tokens["attention_mask"][3].sum().item() == 6
    assert tokens["input_ids"][3, -1].item() == tokenizer.sep_token_id
    with torch.inference_mode():
        hidden = encoder(**tokens, output_hidden_states=True).hidden_states
    for layer in layers:
        ref = hidden[layer].cpu().numpy()
        for row in range(len(titles)):
            keep = (tokens["attention_mask"][row].bool() & ~special[row].bool()).numpy()
            mean = ref[row, keep].mean(axis=0) if keep.any() else ref[row, 0]
            np.testing.assert_allclose(actual[layer, "mean"][row], mean, atol=2e-6)
        np.testing.assert_allclose(actual[layer, "cls"], ref[:, 0], atol=2e-6)
        for method in ("cls", "mean"):
            assert actual[layer, method].dtype == np.float32
            np.testing.assert_allclose(actual[layer, method], solo[layer, method], atol=3e-6)

    last = deep.extract(encoder, tokenizer, titles, length=6, batch=4)
    np.testing.assert_allclose(last[-1, "mean"], actual[12, "mean"], atol=2e-6)
    empty = deep.extract(encoder, tokenizer, [], layers=(1, 12))
    assert all(arr.shape == (0, 16) for arr in empty.values())


@pytest.mark.parametrize("mode", ["linear", "fusion", "frozen"])
def test_optimizer_updates_correct_parameters(tokenizer, mode):
    deep.seed_all(17)
    net = deep.Classifier(tiny_encoder(), mode, width=8, dropout=0).train()
    tokens, _ = deep.batch_tokens(tokenizer, ["graph model", "index search"], 12, "cpu")
    features = torch.randn(2, len(deep.FEATURES))
    shared = net.encoder.embeddings.word_embeddings.weight
    head = next(net.head.parameters())
    before_shared = shared.detach().clone()
    before_head = head.detach().clone()
    opt = torch.optim.SGD((p for p in net.parameters() if p.requires_grad), lr=.1)

    logits = net(tokens, features)
    assert logits.shape == (2, 2)
    torch.nn.functional.cross_entropy(logits, torch.tensor([0, 1])).backward()
    if mode == "frozen":
        assert not net.encoder.training
        assert all(p.grad is None for p in net.encoder.parameters())
    else:
        assert shared.grad is not None
        assert torch.count_nonzero(shared.grad).item() > 0
    opt.step()
    assert not torch.equal(before_head, head)
    assert torch.equal(before_shared, shared) == (mode == "frozen")


def test_matched_ablation_feature_and_gradient_paths(tokenizer):
    deep.seed_all(111)
    fusion = deep.Classifier(tiny_encoder(), "fusion", width=8, dropout=0).eval()
    zero = deep.Classifier(tiny_encoder(), "zero", width=8, dropout=0).eval()
    zero.load_state_dict(fusion.state_dict(), strict=True)
    tokens, _ = deep.batch_tokens(tokenizer, ["graph", "index"], 12, "cpu")
    width = len(deep.FEATURES)
    features = torch.randn(2, width, requires_grad=True)
    no_features = torch.zeros_like(features)

    torch.testing.assert_close(fusion(tokens, no_features), zero(tokens, features))
    torch.testing.assert_close(zero(tokens, features), zero(tokens, features + 7))
    assert not torch.allclose(fusion(tokens, features), fusion(tokens, no_features))

    fusion(tokens, features).sum().backward()
    assert features.grad is not None and torch.count_nonzero(features.grad).item() > 0
    assert torch.count_nonzero(fusion.head[0].weight.grad[:, -width:]).item() > 0
    features.grad = None
    zero(tokens, features).sum().backward()
    assert features.grad is None or torch.count_nonzero(features.grad).item() == 0
    assert torch.count_nonzero(zero.head[0].weight.grad[:, -width:]).item() == 0
    assert torch.count_nonzero(zero.head[0].weight.grad[:, :-width]).item() > 0


def make_rows(pairs, prefix):
    return [{"id": f"{prefix}{i}", "title": title, "label": y}
            for i, (title, y) in enumerate(pairs)]


def compare_state(a, b):
    assert a.keys() == b.keys()
    for name in a:
        torch.testing.assert_close(a[name], b[name], rtol=0, atol=0)


def test_resume_matches_uninterrupted_training_and_predictor(tmp_path, tokenizer, monkeypatch):
    cfg = dict(
        model="M14", seed=25, batch=2, length=12, width=8, dropout=.2,
        lr=.002, weight_decay=.01, warmup=.25, epochs=2, device="cpu",
    )
    train = make_rows([
        ("graph learning", 1), ("index retrieval", 0), ("language model", 1),
        ("search index", 0), ("model learning paper", 1), ("search study", 0),
    ], "tr")
    valid = make_rows([("graph model", 1), ("retrieval index", 0),
                       ("learning study", 1), ("index paper", 0)], "v")
    clean, interrupted = tmp_path / "clean", tmp_path / "interrupted"
    for directory in (clean, interrupted):
        directory.mkdir()
        deep.json_save(directory / "config.json", cfg)

    def train_run(directory, resume):
        deep.seed_all(cfg["seed"])
        deep.fine_fit(directory, cfg, tiny_encoder(), tokenizer, train, valid, resume)

    train_run(clean, False)
    save_json = deep.json_save

    class StopAfterFirstEpoch(Exception):
        pass

    def interrupt_after_checkpoint(path, value):
        save_json(path, value)
        if path == interrupted / "history.json" and len(value) == 1:
            assert (interrupted / "last.pt").is_file()
            raise StopAfterFirstEpoch

    with monkeypatch.context() as patch:
        patch.setattr(deep, "json_save", interrupt_after_checkpoint)
        with pytest.raises(StopAfterFirstEpoch):
            train_run(interrupted, False)
    train_run(interrupted, True)

    def load(path):
        return torch.load(path, map_location="cpu", weights_only=True)

    a, b = (load(directory / "last.pt") for directory in (clean, interrupted))
    assert a["epoch"] == b["epoch"] == 1
    assert a["scheduler"] == b["scheduler"]
    assert a["best"] == b["best"]
    assert len(a["history"]) == len(b["history"]) == 2
    for rec1, rec2 in zip(a["history"], b["history"]):
        assert rec1["loss"] == rec2["loss"]
        assert rec1["macro_f1"] == rec2["macro_f1"]
    compare_state(a["model"], b["model"])
    compare_state(load(clean / "best.pt"), load(interrupted / "best.pt"))
    assert a["optimizer"]["param_groups"] == b["optimizer"]["param_groups"]
    for key, state in a["optimizer"]["state"].items():
        compare_state(state, b["optimizer"]["state"][key])

    monkeypatch.setattr(deep, "load_encoder", lambda name, device: (tokenizer, tiny_encoder()))
    pred = deep.Predictor(interrupted, device="cpu")
    records = [json.loads(line) for line in
               (interrupted / "validation_scores.jsonl").read_text().splitlines()]
    assert [row["id"] for row in records] == [row["id"] for row in valid]
    scores = pred.score([row["title"] for row in valid])
    np.testing.assert_allclose(scores, [row["score"] for row in records], atol=1e-6)
    assert pred.score([]).shape == (0,)
    assert np.all(pred.score(["", " \t "]) > 0)
    assert pred.embeddings(["graph"], layers=(1,))[(1, "cls")].shape == (1, 16)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS device required")
def test_mps_inference_uses_float32(tokenizer):
    from sklearn.preprocessing import StandardScaler

    titles = ["graph search", "language model"]
    raw = deep.structure(titles)
    features = StandardScaler().fit_transform(raw).astype(np.float32)
    net = deep.Classifier(tiny_encoder(), "fusion", width=8, dropout=0).to("mps")
    scores = deep.neural_scores(net, tokenizer, titles, features,
                                {"device": "mps", "batch": 2, "length": 12})
    assert scores.dtype == np.float32
    assert np.isfinite(scores).all()


@pytest.mark.skipif(os.getenv("DEEP_PRETRAINED_SMOKE") != "1",
                    reason="enable local official weights with DEEP_PRETRAINED_SMOKE=1")
@pytest.mark.parametrize("name", ["bert", "scibert"])
def test_local_pretrained_encoder_smoke(name):
    tokenizer, encoder = deep.load_encoder(name, "cpu")
    assert encoder.config.num_hidden_layers == 12
    assert encoder.config.hidden_size == 768
    outputs = deep.extract(encoder, tokenizer, ["Neural information retrieval", "Graph search"],
                           layers=(1, 6, 12), length=16, batch=2)
    for vectors in outputs.values():
        assert vectors.shape == (2, 768)
        assert np.isfinite(vectors).all()
        assert not np.allclose(vectors[0], vectors[1])


def test_cached_frozen_head_matches_direct_forward(tokenizer):
    deep.seed_all(42)
    net = deep.Classifier(tiny_encoder(), "frozen", width=8, dropout=0).eval()
    titles = ["graph retrieval", "paper", "language index"]
    cfg = {"device":"cpu", "batch":2, "length":12}
    vectors = deep.extract(net.encoder, tokenizer, titles, methods=("cls",), length=12, batch=2)[-1,"cls"]
    features = deep.structure(titles)
    direct = deep.neural_scores(net, tokenizer, titles, features, cfg)
    from_cache = deep.neural_scores(net, tokenizer, titles, features, cfg, vectors)
    np.testing.assert_allclose(direct, from_cache, atol=1e-6)


def test_feature_cache_key_changes_on_modified_file(tmp_path):
    path = tmp_path/"train.jsonl"
    path.write_text('{"id":"one","title":"word","label":1}')
    first = deep.hash_files([path])
    assert first == deep.hash_files([path])
    path.write_text('{"id":"two","title":"word","label":1}')
    assert first != deep.hash_files([path])

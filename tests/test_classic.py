import joblib
import numpy as np
import pytest
from scipy.sparse import csr_matrix
from sklearn.naive_bayes import MultinomialNB

from scholar_title.classic import ClassicPredictor, HandNB, MODELS, train_vectors
from scholar_title.structure import FEATURE_NAMES, structure_features


TITLES = ["study of cells", "study of tumors", "cells and tumors",
          "buy red shoes", "red shoes online", "buy shoes online"]
Y = [1, 1, 1, 0, 0, 0]


def test_hand_nb_unknown_and_imbalanced_priors():
    x = csr_matrix([[0, 2], [0, 1], [3, 0]])
    y = [0, 0, 1]
    test = csr_matrix([[0, 0], [0, 4], [5, 0]])
    ours = HandNB(0.7).fit(x, y)
    reference = MultinomialNB(alpha=0.7).fit(x, y)
    np.testing.assert_array_equal(ours.predict(test), reference.predict(test))
    np.testing.assert_allclose(ours.feature_log_prob_, reference.feature_log_prob_)


@pytest.fixture(scope="module")
def bank():
    return train_vectors(TITLES, 42, dimension=8)


@pytest.mark.parametrize("model", MODELS)
def test_reload_oov_and_single_batch_consistency(tmp_path, model, bank):
    fitted = ClassicPredictor(model=model, dimension=8).fit(TITLES, Y, bank)
    probes = ["", "unknownxyz", "study of cells"]
    before = fitted.predict_scores(probes)
    assert np.isfinite(before).all()
    np.testing.assert_array_equal(fitted.predict(["", " \t "]), [1, 1])
    assert fitted.features(probes).shape[0] == 3
    path = tmp_path / "model.joblib"
    joblib.dump(fitted, path)
    loaded = joblib.load(path)
    np.testing.assert_allclose(before, [loaded.predict_scores([t])[0] for t in probes])
    np.testing.assert_array_equal(loaded.predict(probes), before > 0)


def test_format_case_and_empty():
    feats = structure_features(["", "ATP: 2D", "atp: 2d"])
    assert feats.shape == (3, len(FEATURE_NAMES))
    assert np.isfinite(feats).all()
    assert feats[1, FEATURE_NAMES.index("uppercase_fraction")] > feats[2, 3]


@pytest.mark.parametrize("invalid", [2, -1, 1.5, "Y", None])
def test_reject_unknown_training_labels(invalid):
    from scholar_title.decision import binary_labels
    with pytest.raises(ValueError, match="binary labels"):
        binary_labels([0, invalid])

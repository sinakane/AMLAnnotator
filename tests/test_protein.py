import numpy as np
import pandas as pd
import pytest
import anndata as ad
from scipy import sparse

from amlannotator import ProteinPredictor


@pytest.fixture(scope="module")
def pp():
    return ProteinPredictor()


def counts(genes, n=40, seed=0):
    rng = np.random.default_rng(seed)
    X = sparse.csr_matrix(rng.poisson(0.3, (n, len(genes))).astype(np.float32))
    return ad.AnnData(X, var=pd.DataFrame(index=list(genes)))


def test_output(pp):
    a = pp.predict(counts(pp.genes))
    P = a.obsm["predicted_adt"]
    assert list(P.columns) == list(pp.proteins)
    assert P.shape == (40, 69)
    assert np.isfinite(P.values).all()
    assert P.values.std(0).min() > 0
    assert a.obsm["predicted_adt_positive"].values.dtype == bool


def test_gene_order(pp):
    a = counts(pp.genes)
    ref = pp.predict(a.copy()).obsm["predicted_adt"].values
    perm = np.random.default_rng(1).permutation(a.n_vars)
    out = pp.predict(a[:, perm].copy()).obsm["predicted_adt"].values
    assert np.allclose(ref, out, atol=1e-4)


def test_layer(pp):
    a = counts(pp.genes)
    a.layers["raw_counts"] = a.X.copy()
    a.X = a.X * 0
    out = pp.predict(a, layer="raw_counts").obsm["predicted_adt"].values
    assert np.allclose(out, pp.predict(counts(pp.genes)).obsm["predicted_adt"].values)
    with pytest.raises(KeyError):
        pp.predict(a, layer="nope")


def test_missing_genes(pp):
    with pytest.warns(UserWarning, match="not found"):
        a = pp.predict(counts(pp.genes[: int(len(pp.genes) * 0.7)]))
    assert a.uns["predicted_adt"]["genes_found"] == pytest.approx(0.7, abs=0.01)
    with pytest.raises(ValueError):
        pp.predict(counts(pp.genes[:500]))


def test_normalised_input_warns(pp):
    a = counts(pp.genes)
    a.X = a.X.multiply(0.37).tocsr()
    with pytest.warns(UserWarning, match="raw counts"):
        pp.predict(a)

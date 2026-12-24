"""
Surface protein (ADT) prediction from RNA.
"""

import os
import warnings
import numpy as np
import pandas as pd
from scipy import sparse


MODEL_PATH = os.path.join(os.path.dirname(__file__), "protein_models", "ridge_v1.npz")


class ProteinPredictor:
    """
    Predict surface protein levels from scRNA-seq counts.

    Ridge regression trained on the paediatric AML CITE-seq cohort
    (92,951 cells, 31 samples, 69 proteins). Input features are
    log-normalised counts of 3,000 variable genes plus the genes encoding
    the proteins. Predictions are on the scale of the measured ADT
    (centred log-ratio of raw counts).

    Cell-level accuracy is moderate (median within-sample Spearman 0.34 on
    held-out patients, 0.24 on an external dataset) and differs a lot
    between proteins, so predictions are more reliable as fractions of
    positive cells per population than for single cells.

    Examples
    --------
    >>> from amlannotator import ProteinPredictor
    >>> pp = ProteinPredictor()
    >>> adata = pp.predict(adata, layer="raw_counts")
    >>> adata.obsm["predicted_adt"][["CD371", "CD84"]]
    """

    def __init__(self):
        z = np.load(MODEL_PATH, allow_pickle=False)
        self.genes = z["genes"].astype(str)
        self.proteins = z["proteins"].astype(str)
        self.encoding_genes = dict(zip(self.proteins, z["encoding_genes"].astype(str)))
        self.thresholds = pd.Series(z["thresholds"], index=self.proteins)
        self._W = z["W"]
        self._b = z["b"]

    def predict(self, adata, layer=None, copy=False, key_added="predicted_adt"):
        """
        Predict the 69 proteins for every cell.

        Parameters
        ----------
        adata : anndata.AnnData
            Raw counts, gene symbols in var_names.
        layer : str, optional
            Layer with the raw counts. If None, uses adata.X.
        copy : bool, default False
            If True, return a copy of the AnnData object.
        key_added : str, default "predicted_adt"
            Key in adata.obsm for the predictions.

        Returns
        -------
        adata : anndata.AnnData
            With ``obsm[key_added]`` (cells x proteins, DataFrame) and
            ``obsm[key_added + "_positive"]`` (bool, prediction above the
            protein's threshold). The thresholds reproduce the measured
            fraction of positive cells on held-out patients of the
            training cohort.
        """
        if copy:
            adata = adata.copy()

        X = adata.X if layer is None else adata.layers[layer]
        X = sparse.csr_matrix(X, dtype=np.float32)

        # log-normalised input gives nonsense here and is easy to pass by mistake
        if X.nnz and not np.allclose(X.data[:10000], np.round(X.data[:10000])):
            warnings.warn("Input does not look like raw counts; the model expects raw counts.")

        idx = pd.Index(adata.var_names).get_indexer(self.genes)
        found = idx >= 0
        if found.mean() < 0.5:
            raise ValueError(
                f"Only {found.sum()}/{len(self.genes)} model genes are in the input data. "
                f"Check that var_names are gene symbols."
            )
        if found.mean() < 0.8:
            warnings.warn(
                f"{(~found).sum()}/{len(self.genes)} model genes not found; they are set to zero."
            )

        total = np.asarray(X.sum(1)).ravel()
        total[total == 0] = 1
        L = sparse.diags(1e4 / total).dot(X).tocsc()
        L.data = np.log1p(L.data)

        pred = L[:, idx[found]].dot(self._W[found]) + self._b
        pred = pd.DataFrame(pred, index=adata.obs_names, columns=self.proteins)

        adata.obsm[key_added] = pred
        adata.obsm[key_added + "_positive"] = pred > self.thresholds
        adata.uns[key_added] = {"model": "ridge_v1", "genes_found": float(found.mean())}
        return adata

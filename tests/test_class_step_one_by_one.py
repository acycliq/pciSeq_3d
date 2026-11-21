"""
The class step goes over the cells one at a time.

It used to update every cell at once, each one reading what its neighbours
were on the pass before. Two cells that are each other's closest neighbour, and
whose gene counts do not say much, then swap classes on every pass and never
stop: A copies what B was, B copies what A was. Going one cell at a time, B
looks at A after A has moved and the two end up agreeing.

NOTE: _all_at_once below is the old update, kept here so the test can show
what it did. It is not used anywhere in the package any more.
"""
import numpy as np
from scipy.special import softmax

from pciSeq.src.core.utils.numba_kernels import class_prob_kernel


def _two_cells():
    """Two cells, two classes. Each cell is the other's only neighbour, the
    gene counts are indifferent (same score for both classes) and they start
    on different classes."""
    base = np.zeros((2, 2))
    nbrs_idx = np.array([[1], [0]])
    nbrs_w = np.ones((2, 1))
    classProb = np.array([[0.9, 0.1], [0.1, 0.9]])
    return base, nbrs_idx, nbrs_w, classProb


def _all_at_once(base, nbrs_idx, nbrs_w, mrf_beta, classProb):
    """The old update: every cell reads the neighbours of the pass before."""
    support = (classProb[nbrs_idx] * nbrs_w[:, :, None]).sum(axis=1)
    return softmax(base + mrf_beta * support, axis=1)


def _one_by_one(base, nbrs_idx, nbrs_w, mrf_beta, classProb):
    out = classProb.copy()
    mrf = np.empty_like(base)
    class_prob_kernel(base, nbrs_idx, nbrs_w, np.eye(base.shape[1]), False, mrf_beta, out, mrf)
    return out


def test_all_at_once_swaps_for_ever():
    base, nbrs_idx, nbrs_w, start = _two_cells()
    cp = start
    tops = []
    for _ in range(20):
        cp = _all_at_once(base, nbrs_idx, nbrs_w, 5.0, cp)
        tops.append(tuple(cp.argmax(axis=1)))
    # the two cells never agree, and they swap on every pass
    assert all(a != b for a, b in tops)
    assert tops[0::2] == [tops[0]] * 10 and tops[1::2] == [tops[1]] * 10 and tops[0] != tops[1]


def test_one_by_one_settles():
    base, nbrs_idx, nbrs_w, start = _two_cells()
    cp = start
    for _ in range(20):
        new = _one_by_one(base, nbrs_idx, nbrs_w, 5.0, cp)
        change = np.abs(new - cp).max()
        cp = new
    # the two cells agree and nothing moves any more
    assert cp[0].argmax() == cp[1].argmax()
    assert change < 1e-9


def test_one_by_one_reads_the_cells_already_done():
    """Cell 1 must see the new probs of cell 0, not the ones it came in with."""
    base, nbrs_idx, nbrs_w, start = _two_cells()
    out = _one_by_one(base, nbrs_idx, nbrs_w, 5.0, start)
    first = softmax(base[0] + 5.0 * start[1])
    second = softmax(base[1] + 5.0 * first)
    np.testing.assert_allclose(out[0], first, rtol=1e-12)
    np.testing.assert_allclose(out[1], second, rtol=1e-12)


def test_no_neighbour_term_is_the_plain_softmax(minimal_varbayes):
    """With mrf_beta 0 the order of the cells cannot matter: the step is the
    softmax of the gene count loglik plus the log prior, as it always was."""
    vb = minimal_varbayes
    vb.config['mrf_beta'] = 0.0
    vb.initialise_state()
    vb.geneCount_upd()
    vb.gamma_upd()
    vb.cell_to_cellType_numba()
    wanted = softmax(vb.cells.nb_contr.sum(axis=1).astype(np.float64) + vb.cellTypes.log_prior, axis=1)
    np.testing.assert_allclose(vb.cells.classProb, wanted, rtol=1e-5, atol=1e-7)
    assert not vb.cells.mrf.any()

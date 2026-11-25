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
from functools import partial
from types import SimpleNamespace

import numpy as np
from scipy.special import softmax

from pciSeq.src.core.datatypes.cells import Cells
from pciSeq.src.core.main import VarBayes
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


def _many_cells(nC=500, nK=7, nN=9):
    """Enough of a VarBayes for the class step: 500 cells with random
    neighbours, distances and starting class probs, and three classes pooled.

    Built by hand, with its own random numbers, so that it does not draw from
    the generator the other tests share.
    """
    rng = np.random.default_rng(0)
    names = ['class_%d' % k for k in range(nK)]
    indices = np.array([rng.choice(np.delete(np.arange(nC), c), nN, replace=False) for c in range(nC)])
    cells = SimpleNamespace(
        nbrs={'indices': indices, 'distances': rng.uniform(5, 60, (nC, nN))},
        class_names=names,
        classProb=None,
        mrf=None,
        config={'mrf_beta': 1.5, 'mrf_pooled_classes': [[names[1], names[3], names[4]]]},
    )
    # the real methods, on the stand-in
    cells.mrf_weights = partial(Cells.mrf_weights, cells)
    cells.class_pooling = partial(Cells.class_pooling, cells)
    cells.mrf_support = partial(Cells.mrf_support, cells)
    vb = SimpleNamespace(cells=cells, config=cells.config, nK=nK)
    base = rng.normal(0, 5, (nC, nK))
    start = rng.dirichlet(np.ones(nK), nC)
    return vb, base, start


def test_kernel_matches_the_plain_loop_on_many_cells():
    """Both ways through VarBayes._class_prob_one_by_one, the plain loop and
    the kernel, on 500 cells that all start somewhere else, with pooled
    classes. Same class probs and same mrf rows."""
    vb, base, start = _many_cells()

    vb.cells.classProb = start.copy()
    VarBayes._class_prob_one_by_one(vb, base, use_numba=False)
    prob_loop, mrf_loop = vb.cells.classProb, vb.cells.mrf

    vb.cells.classProb = start.copy()
    VarBayes._class_prob_one_by_one(vb, base, use_numba=True)
    prob_kernel, mrf_kernel = vb.cells.classProb, vb.cells.mrf

    np.testing.assert_allclose(prob_kernel, prob_loop, rtol=1e-12, atol=1e-15)
    np.testing.assert_allclose(mrf_kernel, mrf_loop, rtol=1e-12, atol=1e-15)
    # the pooled classes get the same neighbour term
    np.testing.assert_allclose(mrf_kernel[:, 1], mrf_kernel[:, 3], rtol=1e-12)
    np.testing.assert_allclose(mrf_kernel[:, 1], mrf_kernel[:, 4], rtol=1e-12)


def test_first_cell_agrees_with_all_at_once():
    """Row 0 goes first, none of its neighbours has moved yet, so it must get
    what Cells.mrf_support (every cell in one go) gives it from the start
    values. The cells after it read cells that have moved, so they must not
    all agree, or a kernel that reads the old values would pass too."""
    vb, base, start = _many_cells()
    vb.cells.classProb = start.copy()
    at_once_mrf = 1.5 * vb.cells.mrf_support()
    at_once = softmax(base + at_once_mrf, axis=1)

    VarBayes._class_prob_one_by_one(vb, base, use_numba=True)
    np.testing.assert_allclose(vb.cells.mrf[0], at_once_mrf[0], rtol=1e-12)
    np.testing.assert_allclose(vb.cells.classProb[0], at_once[0], rtol=1e-12, atol=1e-15)
    assert np.abs(vb.cells.classProb - at_once).max() > 1e-3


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

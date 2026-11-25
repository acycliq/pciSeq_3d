"""
Checks the spot step now that SpotReg is added outside the scale factors.

For a spot of gene g and a cell under class k the spot step scores the log of
the counts the cell expects of that gene. That used to be

    log( (mu + SpotReg) * theta * gamma * eta )

and is now

    log( mu * theta * gamma * eta + SpotReg )

with gamma and eta as exp of their expected log. In the old form a small theta
scaled the SpotReg down too, so a real class could expect less of a gene than
the Zero class does. Small cells then lost their reads as soon as they got a
real class, went back to Zero, gained the reads again, and round and round.

NOTE: _spots_to_cell_kernel_eps_inside below is spots_to_cell_numba_kernel as
it was before this change. It is not used anywhere in pciSeq anymore, it lives
here only to check the new code against.

NOTE: _patch_table is how the change was first tried, before it was written
into the kernel: a run script built this cells x genes x classes table on
every pass and handed it to the old kernel in the place of log gamma, with the
other terms set to nothing. The first fits with the change were made that way,
so the new kernel has to give what that gave.
"""
import numpy as np
from numba import njit, prange

from pciSeq.src.core.utils.numba_kernels import spots_to_cell_numba_kernel

SPOTREG = 0.1


@njit(parallel=True)
def _spots_to_cell_kernel_eps_inside(parent, gene_id, classProb, log_gamma_bar, log_theta,
                                     log_mean_expression, logeta_bar, nNb,
                                     wSpotCell, attention, expr_fluct, cell_ineff, gene_ineff):
    """NOTE: the spot kernel before SpotReg moved outside the scale factors.
    log_mean_expression is log(mu + SpotReg), genes x classes."""
    nS = parent.shape[0]
    nK = classProb.shape[1]
    for s in prange(nS):
        g = gene_id[s]
        le = logeta_bar[s]
        for n in range(nNb):
            cell = parent[s, n]
            t1 = 0.0
            t2 = 0.0
            t3 = 0.0
            for k in range(nK):
                cpk = classProb[cell, k]
                t1 += log_mean_expression[g, k] * cpk
                t2 += cpk * log_gamma_bar[cell, g, k]
                t3 += cpk * log_theta[cell, k]
            wSpotCell[s, n] = t1 + t2 + t3 + le
            attention[s, n] = t1
            expr_fluct[s, n] = t2
            cell_ineff[s, n] = t3
            gene_ineff[s, n] = le


def _patch_table(log_gamma_bar, mu, logeta, theta, SpotReg):
    """NOTE: the table of the first try, float32 all the way like the run script had it."""
    T = np.exp(log_gamma_bar)
    T *= mu.astype(np.float32)[None, :, :]
    T *= np.exp(logeta.astype(np.float32))[None, :, None]
    T *= theta.astype(np.float32)[:, None, :]
    T += np.float32(SpotReg)
    np.log(T, out=T)
    return T


def _inputs(nS=4000, nC=60, nG=12, nK=6, nNb=4, zero_expression=True):
    """Spots, cells and a reference made by hand, the last class is Zero.
    Own random numbers, so nothing is drawn from the generator the other
    tests share."""
    rng = np.random.default_rng(0)
    d = dict(nNb=nNb)
    d['parent'] = rng.integers(0, nC, (nS, nNb + 1))
    d['gene_id'] = rng.integers(0, nG, nS)
    d['classProb'] = rng.dirichlet(np.full(nK, 0.3), nC)
    d['mu'] = rng.uniform(0.01, 30, (nG, nK))
    if zero_expression:
        d['mu'][rng.random((nG, nK)) < 0.2] = 0.0    # genes a class does not express at all
    d['mu'][:, -1] = 0.0                             # Zero expresses nothing
    d['theta'] = rng.uniform(0.05, 3, (nC, nK))
    d['theta'][:, -1] = 1.0                          # no theta for Zero
    d['log_gamma_bar'] = rng.normal(0, 0.4, (nC, nG, nK)).astype(np.float32)
    d['log_gamma_bar'][:, :, -1] = 0.0               # nor gamma
    d['logeta'] = rng.normal(0, 0.5, nG)
    return d


def _outs(d):
    shape = d['parent'].shape
    return [np.zeros(shape)] + [np.zeros(shape, dtype=np.float32) for _ in range(4)]


def _new(d, SpotReg=SPOTREG, classProb=None):
    out = _outs(d)
    cp = d['classProb'] if classProb is None else classProb
    spots_to_cell_numba_kernel(d['parent'], d['gene_id'], cp, d['log_gamma_bar'], d['theta'],
                               np.log(d['theta']), d['mu'], d['logeta'], SpotReg, d['nNb'], *out)
    return out


def _old(d, log_gamma_bar, log_theta, log_mu, logeta):
    out = _outs(d)
    _spots_to_cell_kernel_eps_inside(d['parent'], d['gene_id'], d['classProb'], log_gamma_bar, log_theta,
                                     log_mu, logeta[d['gene_id']], d['nNb'], *out)
    return out


def test_the_kernel_gives_what_the_first_try_gave():
    d = _inputs()
    nb = d['nNb']
    score = _new(d)[0]

    T = _patch_table(d['log_gamma_bar'], d['mu'], d['logeta'], d['theta'], SPOTREG)
    nothing = np.zeros_like(d['theta'])
    score_patch = _old(d, T, nothing, np.zeros_like(d['mu']), np.zeros_like(d['logeta']))[0]

    # the table was float32, the kernel adds up in float64
    np.testing.assert_allclose(score[:, :nb], score_patch[:, :nb], rtol=1e-5, atol=1e-5)
    # and it is not what the old kernel gives, or this test is looking at nothing
    score_old = _old(d, d['log_gamma_bar'], np.log(d['theta']), np.log(d['mu'] + SPOTREG), d['logeta'])[0]
    assert np.abs(score[:, :nb] - score_old[:, :nb]).max() > 0.1


def test_with_no_spotreg_it_is_the_old_score():
    """SpotReg at 0 and every class expressing every gene: both forms are
    log(mu * theta * gamma * eta)."""
    d = _inputs(zero_expression=False)
    d['mu'][:, -1] = 1.0
    nb = d['nNb']
    score = _new(d, SpotReg=0.0)[0]
    score_old = _old(d, d['log_gamma_bar'], np.log(d['theta']), np.log(d['mu']), d['logeta'])[0]
    np.testing.assert_allclose(score[:, :nb], score_old[:, :nb], rtol=1e-10, atol=1e-10)


def test_a_zero_cell_expects_spotreg_of_every_gene():
    """All of a cell's class prob on Zero: the score is log(SpotReg), whatever
    the gene and its eta. In the old form eta was in there too."""
    d = _inputs()
    all_zero = np.zeros_like(d['classProb'])
    all_zero[:, -1] = 1.0
    score = _new(d, classProb=all_zero)[0]
    np.testing.assert_allclose(score[:, :d['nNb']], np.log(SPOTREG), rtol=1e-12)


def test_no_class_expects_less_than_zero_does():
    """The point of the change. The lowest any class can expect of a gene is
    SpotReg, so no cell scores a spot under log(SpotReg). The old kernel does,
    for a class with a small theta."""
    d = _inputs()
    nb = d['nNb']
    score = _new(d)[0]
    assert score[:, :nb].min() >= np.log(SPOTREG) - 1e-12

    score_old = _old(d, d['log_gamma_bar'], np.log(d['theta']), np.log(d['mu'] + SPOTREG), d['logeta'])[0]
    assert score_old[:, :nb].min() < np.log(SPOTREG) - 0.5


def test_the_four_terms_still_add_up_to_the_score():
    """diagnostics.db and the explain tools show the score as the sum of
    these. attention is whatever of the score the other three do not hold."""
    d = _inputs()
    nb = d['nNb']
    score, attention, expr_fluct, cell_ineff, gene_ineff = _new(d)
    total = attention.astype(np.float64) + expr_fluct + cell_ineff + gene_ineff
    np.testing.assert_allclose(total[:, :nb], score[:, :nb], rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(gene_ineff[:, :nb], d['logeta'][d['gene_id']][:, None].repeat(nb, 1), rtol=1e-6)
    # the column of the misreads is the caller's, the kernel leaves it alone
    assert not score[:, nb].any()

#! /usr/bin/env python

def test_visualize():
    import sys
    import libdmet.dmet.HubbardBCS as dmet
    from libdmet.routine.localizer import visualize_bath
    import matplotlib
    matplotlib.use('Agg')

    LatSize = (18, 18)
    ImpSize = (2, 2)
    U = 6.0
    Filling = 0.8 / 2.0
    Mu = U * Filling # initial guess of global Mu

    Lat = dmet.SquareLattice(*(LatSize + ImpSize))
    Ham = dmet.Ham(Lat, U)
    Lat.setHam(Ham)
    vcor = dmet.AFInitGuess(ImpSize, U, Filling, rand=0.0)
    GRho, Mu = dmet.HartreeFockBogoliubov(Lat, vcor, Filling, Mu, thrnelec=1e-7)

    visualize_bath(Lat, LatSize, GRho, localize_bath='pm', spin=0, bath_index=None)
    visualize_bath(Lat, LatSize, GRho, localize_bath='scdm', spin=0, bath_index=None)
    sys.modules.pop("libdmet.dmet.Hubbard", None)

def test_hubbard_pm_atomic_guess():
    """
    'atomic' guess of HubbardPM = pyscf atomic_init_guess with the sites as
    the AOs: orbitals that are a rotation of site vectors are rotated back
    onto these sites, and for a molecule with pyscf's orthogonalized AOs as
    the sites it equals pyscf's guess, also for complex orbitals.
    """
    import numpy as np
    from pyscf import gto
    from pyscf.lo import boys, orth
    from libdmet.routine.localizer import HubbardPM, site_init_guess

    rng = np.random.default_rng(1)
    nsite, nmo = 8, 3
    sites = np.eye(nsite)[:, [1, 4, 6]]
    rot = np.linalg.qr(rng.standard_normal((nmo, nmo)))[0]
    u0 = site_init_guess(sites @ rot)
    assert abs(u0.T @ u0 - np.eye(nmo)).max() < 1e-12
    assert abs(sites @ rot @ u0 - sites).max() < 1e-12

    # away from a stationary point get_init_guess returns this guess as is
    mo = np.linalg.qr(sites + 0.3 * rng.standard_normal((nsite, nmo)))[0]
    loc = HubbardPM(gto.M(verbose=0), mo)
    assert abs(loc.get_init_guess('atomic') - site_init_guess(mo)).max() < 1e-12

    # pyscf uses the orbitals in its orthogonalized AOs c (orth_ao), c^H S C;
    # a distorted H2O has no symmetry-tied AO weights, and these two slices
    # select other AOs if weighted by sum_i |C_pi| or by max_i |C_pi|;
    # random complex rotations q5, q8 of the two slices expose a missing
    # conjugation (weights sum_i C_pi^2 or |sum_i C_pi^2|, or u = (U V^H)^T)
    mol = gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.70 0.65',
                basis='631g', verbose=0)
    mf = mol.RHF().run()
    s = mol.intor_symmetric('int1e_ovlp')
    c = orth.orth_ao(mol, s=s)
    q5 = np.linalg.qr(rng.standard_normal((5, 5)) +
                      1j * rng.standard_normal((5, 5)))[0]
    q8 = np.linalg.qr(rng.standard_normal((8, 8)) +
                      1j * rng.standard_normal((8, 8)))[0]
    for orb in (mf.mo_coeff[:, :5], mf.mo_coeff[:, 2:10],
                mf.mo_coeff[:, :5] @ q5, mf.mo_coeff[:, 2:10] @ q8):
        u0 = site_init_guess(c.conj().T @ s @ orb)
        assert abs(u0 - boys.atomic_init_guess(mol, orb)).max() < 1e-12

if __name__ == "__main__":
    test_hubbard_pm_atomic_guess()
    test_visualize()

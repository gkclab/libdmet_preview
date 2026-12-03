#! /usr/bin/env python

"""
Test Edmiston-Ruedenberg localization
"""

def test_ER():
    import numpy as np
    import scipy.linalg as la
    from pyscf import gto, scf, ao2mo
    from libdmet.lo.edmiston import ER, ER_model
    from libdmet.routine.localizer import Localizer as ER_jac
    from libdmet.solver import scf as scf_hp
    from libdmet.utils.misc import mdot

    np.set_printoptions(3, linewidth=1000, suppress=True)
    mol = gto.Mole()
    mol.atom = '''
         He   0.    0.     0.2
         H    0.   -0.5   -0.4
         H    0.    0.5   -0.4
      '''
    mol.basis = '631g'
    mol.build(verbose=4)
    mf = scf.RHF(mol).run()

    eri = mf._eri
    eri_s1 = ao2mo.restore(1, eri, mol.nao_nr())
    jk_func = scf_hp._get_jk

    nmo = 5
    eri_mo = ao2mo.general(eri_s1, (mf.mo_coeff[:,:nmo], mf.mo_coeff[:,:nmo], \
            mf.mo_coeff[:,:nmo], mf.mo_coeff[:,:nmo]))

    localizer2 = ER_jac(eri_mo)
    localizer2.optimize(thr=1e-12)
    f_jac = localizer2.getL()
    C_mo_lo = localizer2.coefs.T

    localizer = ER(mol=None, eri=eri, jk_func=jk_func, \
            mo_coeff=mf.mo_coeff[:, :nmo])
    localizer.conv_tol = 1e-12
    #localizer.init_guess = C_mo_lo
    C_ao_lo = localizer.kernel()
    f_ciah = localizer.cost_function(np.eye(nmo))
    assert abs(f_ciah - f_jac) < 1e-10

    localizer = ER(mol, mo_coeff=mf.mo_coeff[:, :nmo])
    localizer.conv_tol = 1e-12
    localizer.init_guess = 'scdm'
    C_ao_lo = localizer.kernel()
    f_ciah2 = localizer.cost_function(np.eye(nmo))
    assert abs(f_ciah2 - f_jac) < 1e-10

    C_ao_lo, _ = ER_model(mf.mo_coeff[:, :nmo], eri, jk_func=jk_func, \
            num_rand=5, noise=1.0, guess=None, conv_tol=1e-12)
    C_mo_lo = mdot(mf.mo_coeff[:, :nmo].conj().T, mf.get_ovlp(), C_ao_lo)
    localizer = ER(mol=None, eri=eri, jk_func=jk_func, mo_coeff=mf.mo_coeff[:, :nmo])
    f_ciah3 = localizer.cost_function(C_mo_lo)
    assert abs(f_ciah3 - f_jac) < 1e-10

    nmo = 1
    eri_mo = ao2mo.general(eri_s1, (mf.mo_coeff[:,:nmo], mf.mo_coeff[:,:nmo], \
            mf.mo_coeff[:,:nmo], mf.mo_coeff[:,:nmo]))

    localizer2 = ER_jac(eri_mo)
    localizer2.optimize(thr=1e-12)
    f_jac = localizer2.getL()
    C_mo_lo = localizer2.coefs.T

    localizer = ER(mol=None, eri=eri, jk_func=jk_func, \
            mo_coeff=mf.mo_coeff[:, :nmo])
    localizer.conv_tol = 1e-12
    #localizer.init_guess = C_mo_lo
    C_ao_lo = localizer.kernel()
    f_ciah = localizer.cost_function(np.eye(nmo))
    assert abs(f_ciah - f_jac) < 1e-10

    localizer = ER(mol, mo_coeff=mf.mo_coeff[:, :nmo])
    localizer.conv_tol = 1e-12
    localizer.init_guess = 'scdm'
    C_ao_lo = localizer.kernel()
    f_ciah2 = localizer.cost_function(np.eye(nmo))
    assert abs(f_ciah2 - f_jac) < 1e-10

    C_ao_lo, _ = ER_model(mf.mo_coeff[:, :nmo], eri, jk_func=jk_func, \
            num_rand=5, noise=1.0, guess=None, conv_tol=1e-12)
    C_mo_lo = mdot(mf.mo_coeff[:, :nmo].conj().T, mf.get_ovlp(), C_ao_lo)
    localizer = ER(mol=None, eri=eri, jk_func=jk_func, mo_coeff=mf.mo_coeff[:, :nmo])
    f_ciah3 = localizer.cost_function(C_mo_lo)
    assert abs(f_ciah3 - f_jac) < 1e-10

def test_ER_2():
    import numpy as np
    import scipy.linalg as la
    from libdmet.utils import logger as log
    from libdmet.routine.localizer import Localizer
    log.verbose = 'DEBUG1'
    np.random.seed(9)
    norbs = 10
    s = np.random.rand(norbs,norbs,norbs,norbs)
    s = s + np.swapaxes(s, 0, 1)
    s = s + np.swapaxes(s, 2, 3)
    s = s + np.transpose(s, (2, 3, 0, 1))
    loc = Localizer(s)
    loc.optimize()
    R = loc.coefs
    err = loc.Int2e - np.einsum("pi,qj,rk,sl,ijkl->pqrs", R, R, R, R, s)
    log.check(np.allclose(err, 0), "Inconsistent coefficients and integrals,"
              " difference is %.2e", la.norm(err))
    assert np.allclose(err, 0)

def test_ER_mol_atomic_guess():
    """
    ER of the occupied orbitals of a molecule from the default (atomic)
    initial guess reaches the same cost function as pyscf.lo.ER. For this
    C2v H2O both reach a symmetric saddle point (f = 7.8312), not the ER
    maximum (8.4550 from random guesses), so the atomic branch is checked.
    """
    import numpy as np
    from pyscf import gto, lo
    from libdmet.lo import edmiston

    mol = gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587',
                basis='sto3g', verbose=0)
    mf = mol.RHF().run(conv_tol=1e-12)
    orb = mf.mo_coeff[:, mf.mo_occ > 0]
    nmo = orb.shape[1]
    localizer = edmiston.EdmistonRuedenberg(mol, orb)
    assert localizer.init_guess == 'atomic'
    C_ao_lo = localizer.kernel()
    f = edmiston.EdmistonRuedenberg(mol, C_ao_lo).cost_function(np.eye(nmo))

    ref = lo.ER(mol, orb)
    ref.init_guess = 'atomic'
    f_ref = lo.ER(mol, ref.kernel()).cost_function(np.eye(nmo))
    assert abs(f - f_ref) < 1e-8

def test_ER_stability():
    """
    get_jk(u=None) uses the current orbitals, as pyscf >= 2.14 calls
    gen_g_hop() without u in stability(), for a molecule and for a model
    Hamiltonian (mol=None, eri, jk_func, as in ER_model). The stability
    analysis at the saddle point reached from the atomic guess (see
    test_ER_mol_atomic_guess) agrees with pyscf.lo.ER; the cost of the
    returned orbitals does not depend on the sign of the Hessian eigenvector
    here (C2v).
    """
    import numpy as np
    from pyscf import gto, lo, ao2mo
    from libdmet.lo import edmiston
    from libdmet.solver import scf as scf_hp

    mol = gto.M(atom='O 0 0 0; H 0 0.757 0.587; H 0 -0.757 0.587',
                basis='sto3g', verbose=0)
    mf = mol.RHF().run(conv_tol=1e-12)
    orb = mf.mo_coeff[:, mf.mo_occ > 0]
    nmo = orb.shape[1]
    localizer = edmiston.EdmistonRuedenberg(mol, orb)
    vj, vk = localizer.get_jk()
    vj_ref, vk_ref = localizer.get_jk(np.eye(nmo))
    assert abs(vj - vj_ref).max() < 1e-12
    assert abs(vk - vk_ref).max() < 1e-12

    # model path: the orbitals and eri in the Lowdin AOs c; the MO-basis
    # J and K are those of the molecule
    s = mol.intor_symmetric('int1e_ovlp')
    c = lo.orth.lowdin(s)
    eri = ao2mo.restore(1, ao2mo.kernel(mol, c), c.shape[1])
    localizer_m = edmiston.EdmistonRuedenberg(mo_coeff=c.T @ s @ orb, eri=eri,
                                              jk_func=scf_hp._get_jk)
    vj_m, vk_m = localizer_m.get_jk()
    vj_m_ref, vk_m_ref = localizer_m.get_jk(np.eye(nmo))
    assert abs(vj_m - vj_m_ref).max() < 1e-12
    assert abs(vk_m - vk_m_ref).max() < 1e-12
    assert abs(vj_m - vj).max() < 1e-10
    assert abs(vk_m - vk).max() < 1e-10

    if hasattr(localizer, 'stability'): # pyscf >= 2.14
        mo_loc = localizer.kernel()
        mo, stable = localizer.stability(return_status=True)
        mo_ref, stable_ref = lo.ER(mol, mo_loc).stability(return_status=True)
        assert stable == stable_ref
        f = lo.ER(mol, mo).cost_function(np.eye(nmo))
        f_ref = lo.ER(mol, mo_ref).cost_function(np.eye(nmo))
        assert abs(f - f_ref) < 1e-8

if __name__ == "__main__":
    test_ER_stability()
    test_ER_mol_atomic_guess()
    test_ER_2()
    test_ER()

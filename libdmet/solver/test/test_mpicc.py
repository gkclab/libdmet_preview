#! /usr/bin/env python

def t_mpicc(ooccd=False):
    import sys
    import numpy as np
    import scipy.linalg as la

    from pyscf import lib
    from libdmet.solver.scf_solver import SCFSolver
    from libdmet.solver.mpicc import GCCSD
    from libdmet.utils import logger as log
    import libdmet.dmet.HubbardGSO as dmet
    from libdmet.utils.misc import max_abs, mdot
    from libdmet.system.hamiltonian import HamNonInt

    np.set_printoptions(3, linewidth=1000, suppress=True)
    log.verbose = "DEBUG2"

    U = 6.0
    LatSize = [40, 40]
    ImpSize = [2, 2]
    Filling = 1.0 / 2
    int_bath = False
    restricted = False
    use_hcore_as_emb_ham = True
    MaxIter = 50

    Mu = U * Filling
    last_dmu = 0.0
    beta = 1000.0
    imp_fit = False

    DiisStart = 3
    TraceStart = 2
    DiisDim = 4
    dc = dmet.FDiisContext(DiisDim)
    adiis = lib.diis.DIIS()
    adiis.space = DiisDim

    ntotal = Filling * np.prod(LatSize)
    if ntotal - np.round(ntotal) > 1e-5:
        log.warning("rounded total number of electrons to integer %d", \
                np.round(ntotal))
        Filling=float(np.round(ntotal)) / np.prod(LatSize)

    Lat = dmet.SquareLattice(*(LatSize+ImpSize))
    nao = nscsites = Lat.supercell.nsites
    nso = nao * 2

    Ham = dmet.Ham(Lat, U)
    Lat.setHam(Ham, use_hcore_as_emb_ham=use_hcore_as_emb_ham)

    H1_k   = Lat.getH1(kspace=True)
    H2_loc = Lat.getH2(kspace=False)

    vcor        = dmet.AFInitGuess(ImpSize, U, Filling, rand=0.001)
    vcor_mat    = vcor.get()
    vcor_mat[1] = -vcor_mat[1].T
    vcor.assign(vcor_mat)

    # p-h transformed hamiltonian.
    GH1, GH0_from_H1 = dmet.transform_H1_k(H1_k)
    GH2, GH1_from_H2, GH0_from_H2 = dmet.transform_H2_local(H2_loc)
    GH0_from_vcor = -vcor.get()[1].trace() * 0.5
    GH0 = GH0_from_H1 + GH0_from_vcor

    Ham_sl = HamNonInt(Lat, GH1, GH2, Fock=None, ImpJK=None, \
                kspace_input=True, spin_dim_H2=3, H0=GH0)
    Lat.setHam(Ham_sl, use_hcore_as_emb_ham=use_hcore_as_emb_ham)

    if ooccd:
        cisolver = SCFSolver(nproc=2, nthread=4, nnode=1, TmpDir="./tmp", SharedDir=None,
                 restricted=False, Sz=0, bcs=False, ghf=True, tol=1e-10,
                 max_cycle=200,  max_memory=40000, scf_newton=False,
                 mp2=False, oomp2=False, ooccd=True,
                 mc_conv_tol=1e-4, mc_max_cycle=20,
                 ci_conv_tol=None, ci_diis_space=10,
                 tol_normt=1e-5, level_shift=0.01, frozen=0, restart=True,
                 approx_l=False, fix_fcivec=False, use_mpi=True, verbose=5)
    else:
        cisolver = GCCSD(
                nproc = 2, nnode = 1, nthread = 4,
                restricted = restricted, tol = 1e-6
                )

    history = dmet.IterHistory()
    dvcor_per_ele = None

    istep = 0

    is_converged = False
    is_max_cycle = False

    tol_ene  = 1.0e-5
    err_ene  = 1.0

    tol_vcor = 5.0e-5
    err_vcor = 1.0

    e_new  = 0.0
    e_prev = 0.0

    while not is_converged and not is_max_cycle:
        log.section("\nDMET Iteration %d\n", istep)

        log.section("\nsolving mean-field problem\n")
        log.result("Vcor =\n%s", vcor.get())
        log.result("Mu (guess) = %20.12f", Mu)

        GH0_from_vcor = -vcor.get()[1].trace() * 0.5
        Lat.H0 = Lat.Ham.H0 = GH0_from_H1 + GH0_from_vcor

        GRho, Mu, ires = dmet.GHartreeFock(Lat, vcor, Filling, mu0_elec=Mu, \
                beta=beta, fix_mu=False, mu0=None, thrnelec=1e-10, scf=False,
                full_return=True, verbose=1, conv_tol=1e-10)
        GRho_k = ires["rho_k"]
        E_mf   = ires["E"] / nscsites
        log.result("Mean-field energy (per site): %s", E_mf)

        log.section("\nconstructing impurity problem\n")
        ImpHam, H1e, basis = dmet.ConstructImpHam(Lat, GRho, vcor, Mu, \
                matching=False, int_bath=int_bath, hcore_add=GH1_from_H2,
                H0_add=GH0_from_H2 - GH0_from_vcor, localize_bath='scdm')

        ImpHam = dmet.apply_dmu(Lat, ImpHam, basis, last_dmu)
        basis_k = Lat.R2k_basis(basis)

        solver_args={"dm0": dmet.foldRho_k(GRho_k, basis_k), "basis": basis, "fcc_name": "MPICC"}

        GRhoEmb, EnergyEmb, ImpHam, dmu = \
                dmet.SolveImpHam_with_fitting(Lat, Filling, ImpHam, basis, \
                cisolver, thrnelec=2e-5, solver_args=solver_args)

        dmet.SolveImpHam_with_fitting.save("./frecord")

        last_dmu += dmu
        GRhoImp, EnergyImp, nelecImp = \
                dmet.transformResults(GRhoEmb, EnergyEmb, Lat, basis, ImpHam, \
                H1e, Mu, last_dmu=last_dmu, int_bath=int_bath, \
                solver=cisolver)
        log.result("last_dmu : %s", last_dmu)
        log.result("E (DMET) : %s", EnergyImp)

        e_new   = EnergyImp
        de      = EnergyImp - e_prev
        e_prev  = e_new
        err_ene = abs(de)
        dump_res_iter = np.array([Mu, last_dmu, vcor.param, GRhoEmb, basis, GRhoImp], dtype = object)
        np.save('./dmet_iter_%s.npy'%(istep), dump_res_iter)

        log.section("\nfitting correlation potential\n")
        vcor_new, err = dmet.FitVcor(GRhoEmb, Lat, basis, vcor, Mu, \
                beta=beta, CG_check=False, test_grad=True, imp_fit=imp_fit, \
                fix_mu=True, mu0=0.0, method='CG', MaxIter1=1000, \
                ytol=1e-8, gtol=1e-4)

        # Fix trace
        if istep >= TraceStart:
            # to avoid spiral increase of vcor and mu
            log.result("Keep trace of vcor unchanged")
            vcor_new = dmet.keep_vcor_trace_fixed(vcor_new, vcor)

        if istep >= DiisStart:
            pvcor = adiis.update(vcor_new.param)
            dc.nDim = adiis.get_num_vec()
        else:
            pvcor = vcor_new.param

        err_vcor = la.norm(pvcor - vcor.param) / (len(pvcor))
        vcor.update(pvcor)

        history.update(EnergyImp, err, nelecImp, err_vcor, dc)
        history.write_table()

        is_converged = (err_vcor < tol_vcor) and (err_ene < tol_ene) and (istep > 3)
        is_max_cycle = (istep >= MaxIter)
        istep       += 1

    if is_converged:
        log.result("DMET converged")
    else:
        log.result("DMET cannot converge")

    return

def test_mpicc_e_tot():
    """
    mpicc.GCCSD.run and MPIGCCDAsFCISolver.kernel return the total CC energy
    E_HF + E_corr (H0 or ecore included), as cc.CCSD.run and
    cc.CCDAsFCISolver.kernel do:
    (1) GCCSD after the GHF SCF of mpicc_main;
    (2) GCCD of the fixed determinant of MO integrals with ecore (OO-CCD).
    The mpirun call of mpicc_main is replaced by mpicc_main.main in this
    process (a single-process MPI pool).
    """
    import os
    import types
    import tempfile
    import numpy as np
    import pytest
    pytest.importorskip("mpi4pyscf")
    from pyscf import gto, scf, ao2mo
    from libdmet.system import integral
    from libdmet.utils.misc import tile_eri
    from libdmet.solver import cc, mpicc, mpicc_main

    def _call(self):
        mpicc_main.main(os.path.join(self.tmp_dir,
                                     "%s.inp.%03d" % (self.name, self.count)))
        self.count += 1

    mol = gto.M(atom='H 0 0 0; F 0 0 1.1', basis='321g', verbose=0)
    rhf = scf.RHF(mol).run()
    mf = scf.addons.convert_to_ghf(rhf)
    nso = mf.mo_coeff.shape[-1]
    nelec = mol.nelectron
    eri = ao2mo.restore(4, rhf._eri, mol.nao_nr())
    eri = tile_eri(eri, eri, eri)
    dm0 = mf.make_rdm1()
    def make_Ham():
        return integral.Integral(nso, True, False, mf.energy_nuc(),
                                 {"cd": mf.get_hcore()[None]},
                                 {"ccdd": eri[None]}, ovlp=mf.get_ovlp())
    C = mf.mo_coeff
    h1 = C.T @ mf.get_hcore() @ C
    h2 = ao2mo.restore(1, ao2mo.full(eri, C), nso)
    ecore = 1.5

    E_ref = cc.CCSD(ghf=True, tol=1e-10, tol_normt=1e-7).run(
                make_Ham(), nelec=nelec, dm0=dm0)[1]
    E_ccd_ref = cc.CCDAsFCISolver(ghf=True, conv_tol=1e-10,
                                  conv_tol_normt=1e-7).kernel(
                    h1, h2, nso, (nelec//2, nelec//2), ecore=ecore)[0]

    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp) # the solvers write ./tmp, ./int.h5 and ./rdm_gcc.h5
        try:
            solver = mpicc.GCCSD(tol=1e-10, tol_normt=1e-7)
            solver._call = types.MethodType(_call, solver)
            E = solver.run(make_Ham(), nelec=nelec, dm0=dm0)[1]
            print("GCCSD E (mpicc)", E, "E (serial)", E_ref)
            assert abs(E - E_ref) < 1e-8

            fcisolver = mpicc.MPIGCCDAsFCISolver(conv_tol=1e-10,
                                                 conv_tol_normt=1e-7)
            fcisolver._call = types.MethodType(_call, fcisolver)
            E = fcisolver.kernel(h1, h2, nso, (nelec//2, nelec//2),
                                 ecore=ecore)[0]
            print("GCCD E (mpicc)", E, "E (serial)", E_ccd_ref)
            assert abs(E - E_ccd_ref) < 1e-8
        finally:
            os.chdir(cwd)

def test_mpicc_ooccd_approx_l_restart():
    """
    GHF OO-CCD (scf_solver.SCFSolver) with approx_l and restart: the MPI CI
    solver (MPIGCCDAsFCISolver, mpicc_main in this process) gives the total
    energy of the serial one (cc.CCDAsFCISolver). approx_l takes lambda = t
    of each CCD call; the restarted calls restore the t of the previous call
    as the initial guess, not its lambda.
    """
    import os
    import pickle
    import tempfile
    from unittest import mock
    import pytest
    pytest.importorskip("mpi4pyscf")
    from pyscf import gto, scf, ao2mo
    from libdmet.system import integral
    from libdmet.utils.misc import tile_eri
    from libdmet.solver import scf_solver, mpicc, mpicc_main

    restarts = [] # restart flag of each mpicc_main call
    def _call(self):
        fname = os.path.join(self.tmp_dir,
                             "%s.inp.%03d" % (self.name, self.count))
        with open(fname, "rb") as f:
            restarts.append(pickle.load(f)["restart"])
        mpicc_main.main(fname)
        self.count += 1

    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='sto-3g', verbose=0)
    rhf = scf.RHF(mol).run()
    mf = scf.addons.convert_to_ghf(rhf)
    eri = ao2mo.restore(4, rhf._eri, mol.nao_nr())
    Ham = integral.Integral(mf.mo_coeff.shape[-1], True, False,
                            mf.energy_nuc(), {"cd": mf.get_hcore()[None]},
                            {"ccdd": tile_eri(eri, eri, eri)[None]},
                            ovlp=mf.get_ovlp())

    E = []
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        # the solvers write ./tmp, ./int.h5, ./rdm_gcc.h5 and the restart
        # files mcscf_u.npy and fcc__rank0.h5
        os.chdir(tmp)
        try:
            # the MPI CI solver is built in SCFSolver.run
            with mock.patch.object(mpicc.MPIGCCDAsFCISolver, "_call", _call):
                for use_mpi in (False, True):
                    solver = scf_solver.SCFSolver(
                            ghf=True, ooccd=True, use_mpi=use_mpi,
                            restart=True, approx_l=True, mc_conv_tol=1e-8,
                            ci_conv_tol=1e-9, tol_normt=1e-7, scf_newton=False)
                    E.append(solver.run(Ham, nelec=mol.nelectron,
                                        scf_max_cycle=0,
                                        dm0=mf.make_rdm1())[1])
        finally:
            os.chdir(cwd)
    print("OO-CCD E (mpicc)", E[1], "E (serial)", E[0])
    assert restarts.count(True) >= 1 # the MPI solver ran, also restarted
    assert abs(E[1] - E[0]) < 1e-8

def test_mpicc_inp():
    """
    Input of mpicc_main written by mpicc.GCCSD.run and
    MPIGCCDAsFCISolver.kernel (no mpi4pyscf or mpirun: _call loads the input
    as mpicc_main does and writes e_file and rdm_file):
    (1) the customized reference (mo_*_custom) is that of the call, None
        without it, as in cc.CCSD.run;
    (2) GCCSD: scaled exchange (alpha), smearing (beta) and ccd, which
        mpicc_main implements, are written; a run-time ccd equal to that of
        the constructor is accepted;
    (3) MPIGCCDAsFCISolver: no scaled exchange (alpha None) and no smearing
        (beta inf) for the fixed determinant of the MO integrals;
    (4) options of cc.CCSD and cc.CCDAsFCISolver that mpicc_main does not
        implement raise NotImplementedError, at construction, and the
        run-time ccd (differing from that of the constructor), ccsdt and Mu
        of cc.CCSD.run raise it in GCCSD.run.
    """
    import os
    import types
    import pickle
    import tempfile
    import h5py
    import numpy as np
    import pytest
    from libdmet.system import integral
    from libdmet.solver import mpicc

    norb = 4
    nelec = 2
    h1 = np.zeros((norb, norb))
    h2 = np.zeros((norb,) * 4)
    def make_Ham():
        return integral.Integral(norb, True, False, 0.0, {"cd": h1[None]},
                                 {"ccdd": h2[None]}, ovlp=np.eye(norb))

    inps = []
    def _call(self):
        with open(os.path.join(self.tmp_dir, "%s.inp.%03d"
                               % (self.name, self.count)), "rb") as f:
            inp = pickle.load(f)
        inps.append(inp)
        np.save(inp["e_file"], 0.0)
        with h5py.File(inp["rdm_file"], "w") as f:
            f["rdm1"] = np.zeros((norb, norb))
            if inp["calc_rdm2"]:
                f["rdm2"] = np.zeros((norb,) * 4)
        self.count += 1

    mo = {"mo_coeff_custom": np.eye(norb)[::-1],
          "mo_energy_custom": np.arange(norb, dtype=float),
          "mo_occ_custom": np.array([1.0, 1.0, 0.0, 0.0])}
    cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp:
        os.chdir(tmp) # the solvers write ./tmp, ./int.h5 and ./rdm_gcc.h5
        try:
            solver = mpicc.GCCSD()
            solver._call = types.MethodType(_call, solver)
            solver.run(make_Ham(), nelec=nelec)
            solver.run(make_Ham(), nelec=nelec, **mo)
            solver.run(make_Ham(), nelec=nelec)
            for key, val in mo.items():
                assert inps[0][key] is None
                assert np.array_equal(inps[1][key], val)
                assert inps[2][key] is None
            # kept in tmp: a run that does not raise writes its files
            for key, val in (("ccd", True), ("ccsdt", True), ("Mu", 0.1)):
                with pytest.raises(NotImplementedError, match=key):
                    solver.run(make_Ham(), nelec=nelec, **{key: val})

            solver = mpicc.GCCSD(ccd=True, alpha=0.5, beta=10.)
            solver._call = types.MethodType(_call, solver)
            solver.run(make_Ham(), nelec=nelec, ccd=True)
            assert inps[3]["ccd"] is True
            assert inps[3]["alpha"] == 0.5 and inps[3]["beta"] == 10.
            for val in (False, None): # CCSD requested of a CCD solver
                with pytest.raises(NotImplementedError, match="ccd"):
                    solver.run(make_Ham(), nelec=nelec, ccd=val)

            fcisolver = mpicc.MPIGCCDAsFCISolver()
            fcisolver._call = types.MethodType(_call, fcisolver)
            fcisolver.kernel(h1, h2, norb, (nelec//2, nelec//2))
            assert inps[4]["alpha"] is None and inps[4]["beta"] == np.inf
            assert all(inps[4][key] is None for key in mo)
        finally:
            os.chdir(cwd)

    for key, val in (("ghf", False), ("linear", True), ("tcc", True),
                     ("ite", "krylov")):
        with pytest.raises(NotImplementedError, match=key):
            mpicc.GCCSD(**{key: val})
    for key, val in (("linear", True), ("fix_fcivec", True), ("alpha", 0.5),
                     ("Mu", 0.1)):
        with pytest.raises(NotImplementedError, match=key):
            mpicc.MPIGCCDAsFCISolver(**{key: val})
    # as scf_solver.SCFSolver builds it for UHF OO-CCD
    with pytest.raises(NotImplementedError, match="ghf"):
        mpicc.MPIGCCDAsFCISolver(restricted=False, ghf=False)

if __name__ == "__main__":
    test_mpicc_e_tot()
    test_mpicc_ooccd_approx_l_restart()
    test_mpicc_inp()
    t_mpicc(ooccd=True)

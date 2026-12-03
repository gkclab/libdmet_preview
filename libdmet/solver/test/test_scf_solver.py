#! /usr/bin/env python

"""
Test SCFSolver.
"""

def test_rhf_solver():
    import numpy as np
    import pyscf
    from pyscf import ao2mo
    from libdmet.system.integral import Integral
    from libdmet.utils.misc import mdot, max_abs
    from libdmet.solver import impurity_solver

    np.set_printoptions(3, linewidth=1000, suppress=True)

    mol = pyscf.M(
        atom = 'H 0 0 0; F 0 0 1.1',  # in Angstrom
        basis = 'ccpvdz',
    )

    myhf = mol.HF()
    myhf.kernel()
    E_ref = myhf.e_tot
    rdm1_ref = myhf.make_rdm1()

    restricted = True
    bogoliubov = False
    norb = mol.nao_nr()
    H1 = myhf.get_hcore()[None]
    ovlp = myhf.get_ovlp()
    H2 = myhf._eri[None]
    H0 = myhf.energy_nuc()

    Ham = Integral(norb, restricted, bogoliubov, H0, {"cd": H1}, \
            {"ccdd": H2}, ovlp=ovlp)

    solver = impurity_solver.SCFSolver(restricted=restricted, tol=1e-10)
    rdm1, E = solver.run(Ham, nelec=mol.nelectron, dm0=myhf.make_rdm1())
    assert abs(E - E_ref) < 1e-8
    assert max_abs(rdm1 - rdm1_ref * 0.5) < 1e-7

    rdm2 = solver.make_rdm2(ao_repr=True)
    E_from_rdm = np.einsum('pq, qp ->', H1[0], rdm1[0] * 2.0) + \
            0.5 * np.einsum('pqrs, pqrs ->', ao2mo.restore(1, H2[0], norb), \
            rdm2[0]) + H0
    assert abs(E_from_rdm - E_ref) < 1e-8

def test_uhf_solver():
    import os
    import numpy as np

    from pyscf import lib
    from pyscf.pbc.lib import chkfile
    from pyscf.pbc import scf, gto, df, cc, tools

    from libdmet.system import lattice
    from libdmet.basis_transform import make_basis
    from libdmet.lo.iao import reference_mol
    from libdmet.utils import logger as log
    import libdmet.dmet.Hubbard as dmet

    log.verbose = "DEBUG2"
    np.set_printoptions(3, linewidth=1000, suppress=False)
    name = "uhf"

    ### ************************************************************
    ### System settings
    ### ************************************************************

    max_memory = 4000 # 4 G
    cell = gto.Cell()
    cell.a = ''' 10.0    0.0     0.0
                 0.0     10.0    0.0
                 0.0     0.0     3.0 '''
    cell.atom = ''' H 5.0      5.0      0.75
                    H 5.0      5.0      2.25 '''
    cell.basis = '321g'
    cell.verbose = 5
    cell.max_memory = max_memory
    cell.precision = 1e-10
    cell.build(unit='Angstrom')

    cell_mesh = [1, 1, 1]
    ncell_sc = np.prod(cell_mesh)
    cell = tools.pbc.super_cell(cell, cell_mesh)
    natom_sc = cell.natm

    kmesh = [1, 1, 3]
    Lat = lattice.Lattice(cell, kmesh)
    kpts = Lat.kpts
    nao = Lat.nao
    nkpts = Lat.nkpts

    minao = 'minao'
    pmol = reference_mol(cell, minao=minao)
    ncore = 0
    nval = pmol.nao_nr()
    nvirt = cell.nao_nr() - ncore - nval
    Lat.set_val_virt_core(nval, nvirt, ncore)

    exxdiv = None
    kmf_conv_tol = 1e-12
    kmf_max_cycle = 300

    gdf_fname = '%s_gdf_ints.h5'%name
    chkfname = '%s.chk'%name

    ### ************************************************************
    ### DMET settings
    ### ************************************************************

    # system
    Filling = cell.nelectron / (Lat.nscsites*2.0)
    restricted = False
    bogoliubov = False
    int_bath = True
    add_vcor = False
    nscsites = Lat.nscsites
    Mu = 0.0
    last_dmu = 0.0
    beta = np.inf
    #beta = 1000.0

    # DMET SCF control
    MaxIter = 100
    u_tol = 1.0e-4
    E_tol = 1.0e-5 # energy diff per orbital
    iter_tol = 4

    # DIIS
    adiis = lib.diis.DIIS()
    diis_start = 300 # ZHC NOTE FIXME the DIIS
    adiis.space = 4
    dc = dmet.FDiisContext(adiis.space)
    trace_start = 3

    # solver and mu fit
    ncas = nscsites + nval
    nelecas = min((Lat.ncore+Lat.nval)*2, nkpts*cell.nelectron)
    fci_etol = natom_sc * 1e-13
    cc_etol = natom_sc * 1e-8
    cc_ttol = 1e-5
    cisolver = dmet.impurity_solver.SCFSolver(restricted=restricted, tol=cc_etol, max_memory=max_memory)
    solver = cisolver
    nelec_tol = 2.5e-6 # per orbital
    delta = 0.01
    step = 0.1
    load_frecord = False

    # vcor fit
    imp_fit = False
    emb_fit_iter = 200 # embedding fitting
    full_fit_iter = 0
    ytol = 1e-9
    gtol = 1e-5
    CG_check = False

    # vcor initialization
    vcor = dmet.VcorLocal(restricted, bogoliubov, nscsites)
    z_mat = np.zeros((2, nscsites, nscsites))
    vcor.assign(z_mat)

    ### ************************************************************
    ### SCF Mean-field calculation
    ### ************************************************************

    log.section("\nSolving SCF mean-field problem\n")

    gdf = df.GDF(cell, kpts)
    gdf._cderi_to_save = gdf_fname
    #if not os.path.isfile(gdf_fname):
    if True:
        gdf.build()

    #if os.path.isfile(chkfname):
    if False:
        kmf = scf.KUHF(cell, kpts, exxdiv=exxdiv)
        kmf.with_df = gdf
        kmf.with_df._cderi = gdf_fname
        kmf.conv_tol = kmf_conv_tol
        kmf.max_cycle = kmf_max_cycle
        data = chkfile.load(chkfname, 'scf')
        kmf.__dict__.update(data)
    else:
        kmf = scf.KUHF(cell, kpts, exxdiv=exxdiv)
        kmf.with_df = gdf
        kmf.with_df._cderi = gdf_fname
        kmf.conv_tol = kmf_conv_tol
        #kmf.max_cycle = 1
        kmf.chkfile = chkfname
        dm0_a = np.diag([0.5, 0.5, 0.0, 0.0])
        dm0_b = np.diag([0.0, 0.0, 0.5, 0.5])
        dm0 = np.asarray([[dm0_a]*nkpts, [dm0_b]*nkpts])
        kmf.kernel(dm0=dm0)

    log.result("kmf electronic energy: %20.12f", (kmf.e_tot - kmf.energy_nuc())/ncell_sc)

    ### ************************************************************
    ### Pre-processing, LO and subspace partition
    ### ************************************************************

    log.section("\nPre-process, orbital localization and subspace partition\n")
    # IAO
    S_ao_ao = kmf.get_ovlp()
    C_ao_iao, C_ao_iao_val, C_ao_iao_virt = make_basis.get_C_ao_lo_iao(Lat, kmf, minao=minao, full_return=True)
    C_ao_iao = Lat.symmetrize_lo(C_ao_iao)

    assert(nval == C_ao_iao_val.shape[-1])
    C_ao_mo = np.asarray(kmf.mo_coeff)

    # use IAO
    C_ao_lo = C_ao_iao
    Lat.set_Ham(kmf, gdf, C_ao_lo, eri_symmetry=4)

    ### ************************************************************
    ### DMET procedure
    ### ************************************************************

    # DMET main loop
    E_old = 0.0
    conv = False
    history = dmet.IterHistory()
    dVcor_per_ele = None
    if load_frecord:
        dmet.SolveImpHam_with_fitting.load("./frecord")

    for iter in range(MaxIter):
        log.section("\nDMET Iteration %d\n", iter)

        log.section("\nsolving mean-field problem\n")
        log.result("Vcor =\n%s", vcor.get())
        log.result("Mu (guess) = %s", Mu)
        rho, Mu, res = dmet.HartreeFock(Lat, vcor, [Filling, Filling], Mu, beta=beta, ires=True)
        #Lat.update_Ham(rho, rdm1_lo_k=res["rho_k"])
        #Lat.rdm1_lo_k = res["rho_k"]
        #Lat.rdm1_lo_R = rho

        log.section("\nconstructing impurity problem\n")
        ImpHam, H1e, basis = dmet.ConstructImpHam(Lat, rho, vcor, matching=True, int_bath=int_bath, add_vcor=add_vcor,\
                max_memory=max_memory, t_reversal_symm=False, incore=True)
        ImpHam = dmet.apply_dmu(Lat, ImpHam, basis, last_dmu)
        basis_k = Lat.R2k_basis(basis)

        log.section("\nsolving impurity problem\n")
        if iter < 3:
            restart = False
        else:
            solver.optimized = False
            #restart = (dVcor_per_ele < 1e-4)
            restart = False
        solver_args = {"restart": restart, "basis": basis, "nelec": min((Lat.ncore+Lat.nval)*2, nkpts*cell.nelectron), \
                "dm0": dmet.foldRho_k(Lat.rdm1_lo_k, basis_k)}

        rhoEmb, EnergyEmb, ImpHam, dmu = \
            dmet.SolveImpHam_with_fitting(Lat, Filling, ImpHam, basis, solver, \
            solver_args=solver_args, thrnelec=1e+5, \
            delta=delta, step=step)
        dmet.SolveImpHam_with_fitting.save("./frecord")
        last_dmu += dmu

        rhoEmb = dmet.foldRho_k(Lat.rdm1_lo_k, basis_k)
        solver.onepdm = rhoEmb

        rhoImp, EnergyImp, nelecImp = \
            dmet.transformResults(rhoEmb, EnergyEmb, basis, ImpHam, H1e, \
            lattice=Lat, last_dmu=last_dmu, int_bath=int_bath, \
            solver=solver, solver_args=solver_args)

        E_DMET_per_cell = EnergyImp*nscsites / ncell_sc
        log.result("last_dmu = %20.12f", last_dmu)
        log.result("E(DMET) = %20.12f", E_DMET_per_cell)

        assert abs(E_DMET_per_cell - (kmf.e_tot - kmf.energy_nuc())/ncell_sc) < 1e-8
        assert abs(E_DMET_per_cell - res["E"]) < 1e-8
        break

def test_oomp2_solver():
    import numpy as np
    from pyscf import gto, scf, ao2mo
    from libdmet_solid.system import integral
    from libdmet_solid.solver import scf_solver
    from libdmet_solid.utils.misc import tile_eri
    from libdmet.utils import logger as log
    np.set_printoptions(3, linewidth=1000)
    log.verbose = "DEBUG2"

    mol = gto.M(atom = 'H 0 0 0; F 0 0 1.2',
                basis = 'ccpvdz',
                verbose = 4)
    mf = scf.RHF(mol).run()

    mf = scf.addons.convert_to_ghf(mf)
    dm0 = mf.make_rdm1()
    mf.kernel(dm0=dm0)

    ovlp = mf.get_ovlp()
    H0 = mf.energy_nuc()
    H1 = mf.get_hcore()
    H2 = mf._eri
    H2 = ao2mo.restore(4, H2, mol.nao_nr())

    H2 = tile_eri(H2, H2, H2)
    dm0 = mf.make_rdm1()

    Ham = integral.Integral(H1.shape[-1], True, False, H0, {"cd": H1[None]},
                            {"ccdd": H2[None]}, ovlp=ovlp)

    solver = scf_solver.SCFSolver(ghf=True, tol=1e-10, max_cycle=200,
                                  oomp2=True, tol_normt=1e-6, ci_conv_tol=1e-8,
                                  level_shift=0.1, restart=True, mc_conv_tol=1e-6)

    rdm1, E = solver.run(Ham, nelec=mol.nelectron)

    print ("diff to ROOMP2", abs(E - -100.176641888785))
    assert abs(E - -100.176641888785) < 1e-7

def test_uooccd_solver():
    import numpy as np
    from pyscf import gto, scf, ao2mo
    from libdmet_solid.system import integral
    from libdmet_solid.solver import scf_solver
    from libdmet_solid.utils.misc import tile_eri
    from libdmet.utils import logger as log
    np.set_printoptions(3, linewidth=1000)
    log.verbose = "DEBUG2"

    mol = gto.M(atom = 'H 0 0 0; F 0 0 1.2',
                basis = 'ccpvdz',
                verbose = 4)
    mf = scf.RHF(mol).run()

    mf = scf.addons.convert_to_uhf(mf)
    dm0 = mf.make_rdm1()
    mf.kernel(dm0=dm0)

    ovlp = mf.get_ovlp()
    H0 = mf.energy_nuc()
    H1 = mf.get_hcore()
    H2 = mf._eri
    H2 = ao2mo.restore(4, H2, mol.nao_nr())

    dm0 = mf.make_rdm1()

    Ham = integral.Integral(H1.shape[-1], False, False, H0, {"cd": H1[None]},
                            {"ccdd": H2[None]}, ovlp=ovlp)

    solver = scf_solver.SCFSolver(restricted=False, ghf=False, tol=1e-13, max_cycle=200,
                                  ooccd=True, ci_conv_tol=1e-9, tol_normt=1e-7,
                                  level_shift=0.05, mc_conv_tol=1e-6, ci_diis_space=10,
                                  restart=True, approx_l=False, fix_fcivec=False, scf_newton=False)

    rdm1, E = solver.run(Ham, nelec=mol.nelectron, scf_max_cycle=0, dm0=dm0)
    E_ref = -100.180073031997
    print ("diff to ref", abs(E - E_ref))
    assert abs(E - E_ref) < 1e-7

def test_gooccd_solver():
    import numpy as np
    from pyscf import gto, scf, ao2mo
    from libdmet_solid.system import integral
    from libdmet_solid.solver import scf_solver
    from libdmet_solid.utils.misc import tile_eri
    from libdmet.utils import logger as log
    np.set_printoptions(3, linewidth=1000)
    log.verbose = "DEBUG2"

    mol = gto.M(atom = 'H 0 0 0; F 0 0 1.2',
                basis = 'ccpvdz',
                verbose = 4)
    mf = scf.RHF(mol).run()

    mf = scf.addons.convert_to_ghf(mf)
    dm0 = mf.make_rdm1()
    mf.kernel(dm0=dm0)

    ovlp = mf.get_ovlp()
    H0 = mf.energy_nuc()
    H1 = mf.get_hcore()
    H2 = mf._eri
    H2 = ao2mo.restore(4, H2, mol.nao_nr())

    H2 = tile_eri(H2, H2, H2)
    dm0 = mf.make_rdm1()

    Ham = integral.Integral(H1.shape[-1], True, False, H0, {"cd": H1[None]},
                            {"ccdd": H2[None]}, ovlp=ovlp)

    solver = scf_solver.SCFSolver(ghf=True, tol=1e-13, max_cycle=200,
                                  ooccd=True, ci_conv_tol=1e-9, tol_normt=1e-7,
                                  level_shift=0.05, mc_conv_tol=1e-6, ci_diis_space=10,
                                  restart=True, approx_l=False, fix_fcivec=False, scf_newton=False)

    rdm1, E = solver.run(Ham, nelec=mol.nelectron, scf_max_cycle=0, dm0=dm0)
    E_ref = -100.180073031997
    print ("diff to ref", abs(E - E_ref))
    assert abs(E - E_ref) < 1e-7

def test_ooccd_fix_fcivec():
    """
    OO-CCD CI solver (CCDAsFCISolver) with restart and fix_fcivec: a second
    call on the same integrals reuses the amplitudes and skips the CC kernel,
    so its E_HF comes from the fix_fcivec branch (pyscf >= 2.1 eris no longer
    carry e_hf). Both calls give the CCD energy of a fix_fcivec=False solver.
    """
    import numpy as np
    import scipy.linalg as la
    from pyscf import gto, scf, ao2mo
    from libdmet.solver import cc
    from libdmet.utils.misc import tile_eri

    mol = gto.M(atom='H 0 0 0; F 0 0 1.2', basis='sto-3g', verbose=0)
    mf = scf.RHF(mol).run()
    C = mf.mo_coeff
    nmo = C.shape[-1]
    h1 = C.T @ mf.get_hcore() @ C
    eri = ao2mo.full(mf._eri, C)
    nelec = (mol.nelectron // 2, mol.nelectron // 2)
    for ghf in (True, False):
        if ghf:
            norb = nmo * 2
            h1s = la.block_diag(h1, h1)
            h2s = ao2mo.restore(4, tile_eri(eri, eri, eri), norb)
        else:
            norb = nmo
            h1s = np.array((h1, h1))
            h2s = np.array((eri, eri, eri))
        kw = dict(ghf=ghf, restricted=False, conv_tol=1e-10, conv_tol_normt=1e-8,
                  verbose=0)
        e_ref = cc.CCDAsFCISolver(**kw).kernel(h1s, h2s, norb, nelec,
                                               ecore=mf.energy_nuc())[0]
        # fname without a <fname>_u.npy in cwd: no rotation of the amplitudes
        solver = cc.CCDAsFCISolver(restart=True, fix_fcivec=True,
                                   fname='fix_fcivec', **kw)
        for i in range(2):
            e = solver.kernel(h1s, h2s, norb, nelec, ecore=mf.energy_nuc())[0]
            assert abs(e - e_ref) < 1e-10

def test_hf_scaled_beta():
    import numpy as np
    from scipy import linalg as la
    from pyscf import gto, scf, ao2mo
    from libdmet_solid.system import integral
    from libdmet_solid.solver import scf_solver
    from libdmet_solid.utils.misc import tile_eri
    from libdmet.utils import logger as log
    np.set_printoptions(3, linewidth=1000)
    log.verbose = "DEBUG2"

    mol = gto.M(atom = 'H 0 0 0; F 0 0 1.2',
                basis = 'ccpvdz',
                verbose = 4)
    mf = scf.RKS(mol)
    mf.xc = 'HF*0.25'
    from libdmet.routine import pbc_helper as pbc_hp
    #beta = np.inf
    beta = 10.0
    mf = pbc_hp.smearing_(mf, sigma=1.0/beta)
    mf.conv_tol = 1e-11
    E_ref = mf.kernel()

    nao = mol.nao_nr()
    hcore = mf.get_hcore()
    ovlp = mf.get_ovlp()
    eri = ao2mo.restore(4, mf._eri, nao)
    H0 = mf.energy_nuc()
    rdm1 = mf.make_rdm1()

    # UHF
    Ham = integral.Integral(hcore.shape[-1], True, False, H0, {"cd": hcore[None]},
                            {"ccdd": eri[None]}, ovlp=ovlp)

    solver = scf_solver.SCFSolver(ghf=False, restricted=False, tol=1e-7, max_cycle=200,
                                  scf_newton=False, alpha=0.25, beta=beta)

    _, E = solver.run(Ham, nelec=mol.nelectron, scf_max_cycle=200,
                         dm0=np.array((rdm1, rdm1))* 0.5)

    print ("diff to ref", abs(E - E_ref))
    assert abs(E - E_ref) < 1e-7

    # GHF
    H1 = la.block_diag(hcore, hcore)
    ovlp = la.block_diag(ovlp, ovlp)
    H2 = tile_eri(eri, eri, eri)
    rdm1 = la.block_diag(rdm1, rdm1) * 0.5

    Ham = integral.Integral(H1.shape[-1], True, False, H0, {"cd": H1[None]},
                            {"ccdd": H2[None]}, ovlp=ovlp)

    solver = scf_solver.SCFSolver(ghf=True, tol=1e-8, max_cycle=200,
                                  scf_newton=False, alpha=0.25, beta=beta)

    rdm1, E = solver.run(Ham, nelec=mol.nelectron, scf_max_cycle=200, dm0=rdm1)

    print ("diff to ref", abs(E - E_ref))
    assert abs(E - E_ref) < 1e-7

def test_rhf_beta():
    import numpy as np
    from scipy import linalg as la
    from pyscf import gto, scf, ao2mo
    from libdmet_solid.system import integral
    from libdmet_solid.solver import scf_solver
    from libdmet_solid.utils.misc import tile_eri
    from libdmet.utils import logger as log
    np.set_printoptions(3, linewidth=1000)
    log.verbose = "DEBUG2"

    mol = gto.M(atom = 'H 0 0 0; F 0 0 1.2',
                basis = 'ccpvdz',
                verbose = 4)
    mf = scf.RKS(mol)
    mf.xc = 'HF*0.5'
    from libdmet.routine import pbc_helper as pbc_hp
    #beta = np.inf
    beta = 10.0
    mf = pbc_hp.smearing_(mf, sigma=1.0/beta)
    mf.conv_tol = 1e-11
    E_ref = mf.kernel()

    nao = mol.nao_nr()
    hcore = mf.get_hcore()
    ovlp = mf.get_ovlp()
    eri = ao2mo.restore(4, mf._eri, nao)
    H0 = mf.energy_nuc()
    rdm1 = mf.make_rdm1()

    # RHF
    Ham = integral.Integral(hcore.shape[-1], True, False, H0, {"cd": hcore[None]},
                            {"ccdd": eri[None]}, ovlp=ovlp)

    solver = scf_solver.SCFSolver(ghf=False, restricted=True, tol=1e-7, max_cycle=200,
                                  scf_newton=False, alpha=0.5, beta=beta)

    _, E = solver.run(Ham, nelec=mol.nelectron, scf_max_cycle=200,
                      dm0=rdm1)

    print ("diff to ref", abs(E - E_ref))
    assert abs(E - E_ref) < 1e-7

def test_gmp2_smearing():
    """
    GMP2 on a smeared (beta = 10) GHF reference uses the aufbau determinant,
    i.e. the nelec lowest smeared orbitals are occupied: E_corr equals
    1/4 sum_ijab |<ij||ab>|^2 / (e_i + e_j - e_a - e_b).
    """
    import numpy as np
    from scipy.linalg import block_diag
    from pyscf import gto, ao2mo
    from libdmet.system import integral
    from libdmet.solver import scf_solver
    from libdmet.utils.misc import tile_eri

    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='631g', verbose=0)
    mf = mol.RHF().run(conv_tol=1e-12)
    nao = mol.nao_nr()
    h1, ovlp = mf.get_hcore(), mf.get_ovlp()
    eri = ao2mo.restore(4, mf._eri, nao)
    Ham = integral.Integral(2 * nao, True, False, mf.energy_nuc(),
                            {"cd": block_diag(h1, h1)[None]},
                            {"ccdd": tile_eri(eri, eri, eri)[None]},
                            ovlp=block_diag(ovlp, ovlp))
    solver = scf_solver.SCFSolver(ghf=True, mp2=True, beta=10.0, tol=1e-10,
                                  scf_newton=False)
    dm0 = block_diag(mf.make_rdm1(), mf.make_rdm1()) * 0.5
    rdm1, e_corr = solver.run(Ham, nelec=mol.nelectron, dm0=dm0)

    mf_g = solver.scfsolver.mf
    assert mf_g.converged
    assert mf_g.mo_occ.min() > 1e-8 # smeared: no empty orbital

    # (pq|rs) in the spin-orbital AO basis (alpha block, beta block)
    eri1 = ao2mo.restore(1, mf._eri, nao)
    eri_so = np.zeros((2 * nao,) * 4)
    for p in (slice(0, nao), slice(nao, 2 * nao)):
        for r in (slice(0, nao), slice(nao, 2 * nao)):
            eri_so[p, p, r, r] = eri1
    nocc = mol.nelectron
    co = mf_g.mo_coeff[:, :nocc]
    cv = mf_g.mo_coeff[:, nocc:]
    ovov = np.einsum('pqrs, pi, qa, rj, sb -> iajb', eri_so, co, cv, co, cv,
                     optimize=True)
    oovv = ovov.transpose(0, 2, 1, 3) - ovov.transpose(0, 2, 3, 1)
    eia = mf_g.mo_energy[:nocc, None] - mf_g.mo_energy[None, nocc:]
    d = eia[:, None, :, None] + eia[None, :, None, :]
    e_ref = 0.25 * np.sum(oovv**2 / d)
    print("GMP2 E_corr (smearing)", e_corr, "diff to ref", abs(e_corr - e_ref))
    assert abs(e_corr - e_ref) < 1e-8

def test_mp2_unconverged():
    """
    MP2 on an unconverged RHF reference is T2-only (exclude_t1): it is
    invariant to occ-occ and vir-vir rotations, so it equals the closed-shell
    formula in the semicanonical orbitals of the reference Fock matrix.
    """
    import numpy as np
    from pyscf import gto, ao2mo
    from libdmet.system import integral
    from libdmet.solver import scf_solver

    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='631g', verbose=0)
    mf = mol.RHF().run(conv_tol=1e-12)
    nao = mol.nao_nr()
    Ham = integral.Integral(nao, True, False, mf.energy_nuc(),
                            {"cd": mf.get_hcore()[None]}, {"ccdd": mf._eri[None]},
                            ovlp=mf.get_ovlp())
    solver = scf_solver.SCFSolver(restricted=True, mp2=True, tol=1e-10,
                                  scf_newton=False)
    rdm1, e_corr = solver.run(Ham, nelec=mol.nelectron, scf_max_cycle=2,
                              dm0=mf.get_init_guess(key='1e'))
    mf_r = solver.scfsolver.mf
    assert not mf_r.converged

    nocc = mol.nelectron // 2
    fock = mf_r.get_fock(dm=mf_r.make_rdm1(mf_r.mo_coeff, mf_r.mo_occ))
    (eo, co), (ev, cv) = [(e, c.dot(u)) for c in (mf_r.mo_coeff[:, :nocc],
                                              mf_r.mo_coeff[:, nocc:])
                          for e, u in [np.linalg.eigh(c.T.dot(fock).dot(c))]]
    nvir = len(ev)
    ovov = ao2mo.general(mf._eri, (co, cv, co, cv), compact=False)
    ovov = ovov.reshape(nocc, nvir, nocc, nvir)
    d = (eo[:, None, None, None] - ev[None, :, None, None] +
         eo[None, None, :, None] - ev[None, None, None, :])
    e_ref = np.sum(ovov * (2.0 * ovov - ovov.transpose(0, 3, 2, 1)) / d)
    print("MP2 E_corr (unconverged ref)", e_corr, "diff to ref", abs(e_corr - e_ref))
    assert abs(e_corr - e_ref) < 1e-7

def test_mp2_smearing():
    """
    RMP2 / UMP2 on a smeared (beta = 10) closed-shell reference use the
    aufbau determinant: E_corr equals the closed-shell formula with the
    nelec / 2 lowest smeared orbitals occupied (UMP2 = RMP2 here).
    """
    import numpy as np
    from pyscf import gto, ao2mo
    from libdmet.system import integral
    from libdmet.solver import scf_solver

    mol = gto.M(atom='Li 0 0 0; H 0 0 1.6', basis='631g', verbose=0)
    mf = mol.RHF().run(conv_tol=1e-12)
    nao = mol.nao_nr()
    h1, ovlp = mf.get_hcore(), mf.get_ovlp()
    eri = ao2mo.restore(4, mf._eri, nao)
    dm0 = mf.make_rdm1()

    Ham = integral.Integral(nao, True, False, mf.energy_nuc(), {"cd": h1[None]},
                            {"ccdd": mf._eri[None]}, ovlp=ovlp)
    solver = scf_solver.SCFSolver(restricted=True, mp2=True, beta=10.0,
                                  tol=1e-10, scf_newton=False)
    rdm1, e_r = solver.run(Ham, nelec=mol.nelectron, dm0=dm0)
    mf_r = solver.scfsolver.mf
    assert mf_r.converged
    assert mf_r.mo_occ.min() > 1e-8 # smeared: no empty orbital

    nocc = mol.nelectron // 2
    co, cv = mf_r.mo_coeff[:, :nocc], mf_r.mo_coeff[:, nocc:]
    eo, ev = mf_r.mo_energy[:nocc], mf_r.mo_energy[nocc:]
    ovov = ao2mo.general(mf._eri, (co, cv, co, cv), compact=False)
    ovov = ovov.reshape(nocc, len(ev), nocc, len(ev))
    d = (eo[:, None, None, None] - ev[None, :, None, None] +
         eo[None, None, :, None] - ev[None, None, None, :])
    e_ref = np.sum(ovov * (2.0 * ovov - ovov.transpose(0, 3, 2, 1)) / d)
    print("RMP2 E_corr (smearing)", e_r, "diff to ref", abs(e_r - e_ref))
    assert abs(e_r - e_ref) < 1e-8

    Ham = integral.Integral(nao, False, False, mf.energy_nuc(),
                            {"cd": np.array((h1, h1))}, {"ccdd": np.array((eri,) * 3)},
                            ovlp=np.array((ovlp, ovlp)))
    solver = scf_solver.SCFSolver(restricted=False, mp2=True, beta=10.0,
                                  tol=1e-10, scf_newton=False)
    rdm1, e_u = solver.run(Ham, nelec=mol.nelectron, dm0=np.array((dm0, dm0)) * 0.5)
    assert solver.scfsolver.mf.converged
    print("UMP2 E_corr (smearing)", e_u, "diff to ref", abs(e_u - e_ref))
    assert abs(e_u - e_ref) < 1e-7

def test_hf_smearing_newton():
    """
    Smeared RHF, UHF and GGHF (SCFSolver) with scf_newton=True give the
    converged SCF of scf_newton=False (DIIS) and of pyscf's own Fermi
    smearing: pyscf newton keeps the occupations of the initial guess and
    does not optimize fractionally occupied orbitals (it stopped at the
    initial guess, raised TypeError for UHF, and ValueError for GGHF at large
    beta), so it is not used with smearing at any beta < inf. Without
    smearing (beta = inf) newton is used. The same holds for scf.SCF.GHF.
    """
    import numpy as np
    from scipy.linalg import block_diag
    from pyscf import gto, ao2mo
    from pyscf.soscf import newton_ah
    from libdmet.system import integral
    from libdmet.solver import scf, scf_solver
    from libdmet.utils.misc import tile_eri

    mol = gto.M(atom='H 0 0 0; H 0 0 1.6; H 0 0 3.2; H 0 0 4.8', basis='sto3g',
                verbose=0)
    mf = mol.RHF().run(conv_tol=1e-12)
    nao = mol.nao_nr()
    h1, ovlp, H0 = mf.get_hcore(), mf.get_ovlp(), mf.energy_nuc()
    eri = ao2mo.restore(4, mf._eri, nao)
    dm0 = mf.make_rdm1()

    # E(T) (internal energy, mu fitted to nelec) at beta = 5 from pyscf's own
    # Fermi smearing of this molecule, scf.addons.smearing_(mol.RHF(),
    # sigma=0.2, method='fermi'), converged to |g| < 1e-12 (pyscf 2.6.2 to
    # 2.15 agree to 1e-12). At beta = 1000 the occupations are integer: E is
    # the zero-T RHF energy.
    e_ref = {5.0: -1.300740487529, 1000.0: mf.e_tot, np.inf: mf.e_tot}

    Ham_r = integral.Integral(nao, True, False, H0, {"cd": h1[None]},
                              {"ccdd": eri[None]}, ovlp=ovlp)
    Ham_u = integral.Integral(nao, False, False, H0, {"cd": np.array((h1, h1))},
                              {"ccdd": np.array((eri,) * 3)}, ovlp=ovlp)
    Ham_g = integral.Integral(2 * nao, True, False, H0,
                              {"cd": block_diag(h1, h1)[None]},
                              {"ccdd": tile_eri(eri, eri, eri)[None]},
                              ovlp=block_diag(ovlp, ovlp))
    cases = []
    for beta in (5.0, np.inf):
        cases += [(beta, dict(restricted=True), dm0, Ham_r),
                  (beta, dict(restricted=False), np.array((dm0, dm0)) * 0.5,
                   Ham_u),
                  (beta, dict(ghf=True), block_diag(dm0, dm0) * 0.5, Ham_g)]
    # large beta from the default guess
    cases.append((1000.0, dict(ghf=True), None, Ham_g))
    for beta, kwargs, dm, Ham in cases:
        res = []
        for scf_newton in (True, False):
            solver = scf_solver.SCFSolver(beta=beta, tol=1e-10,
                                          scf_newton=scf_newton, **kwargs)
            rdm1, E = solver.run(Ham, nelec=mol.nelectron, dm0=dm)
            assert solver.scfsolver.mf.converged
            # newton only without smearing
            assert (isinstance(solver.scfsolver.mf, newton_ah._CIAH_SOSCF)
                    == (scf_newton and beta == np.inf))
            res.append((E, rdm1))
        (E_newton, rdm1_newton), (E_diis, rdm1_diis) = res
        print(kwargs, "beta", beta, "E (newton)", E_newton, "diff to ref",
              abs(E_newton - e_ref[beta]))
        assert abs(E_newton - e_ref[beta]) < 1e-8
        assert abs(E_newton - E_diis) < 1e-10
        assert np.abs(rdm1_newton - rdm1_diis).max() < 1e-8

    # scf.SCF, shared by all solvers: GHF (Mu = 0) with newton_ah=True
    Ham = integral.Integral(nao, False, False, H0,
                            {"cd": np.array((h1, h1, np.zeros_like(h1)))},
                            {"ccdd": np.array((eri,) * 3)}, ovlp=ovlp)
    for beta in (5.0, np.inf):
        myscf = scf.SCF(newton_ah=True)
        myscf.set_system(mol.nelectron, 0, False, False)
        myscf.set_integral(Ham)
        E = myscf.GHF(Mu=0.0, tol=1e-10, beta=beta,
                      InitGuess=block_diag(dm0, dm0) * 0.5)[0]
        assert myscf.mf.converged
        assert abs(E - e_ref[beta]) < 1e-8
        # newton only without smearing
        assert isinstance(myscf.mf, newton_ah._CIAH_SOSCF) == (beta == np.inf)

if __name__ == "__main__":
    test_hf_smearing_newton()
    test_mp2_smearing()
    test_mp2_unconverged()
    test_gmp2_smearing()
    test_uooccd_solver()
    test_gooccd_solver()
    test_ooccd_fix_fcivec()
    test_rhf_beta()
    test_hf_scaled_beta()
    test_oomp2_solver()
    test_rhf_solver()
    test_uhf_solver()

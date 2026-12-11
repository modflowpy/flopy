import numpy as np
import pytest
import yaml
from modflow_devtools.markers import requires_exe, requires_pkg
from modflow_devtools.misc import set_dir

import flopy
from autotest.conftest import get_example_data_path
from flopy.mf6 import MFSimulation
from flopy.mf6.utils import Mf6Splitter


@requires_exe("mf6")
def test_structured_model_splitter(function_tmpdir):
    sim_path = get_example_data_path() / "mf6-freyberg"
    split_path = function_tmpdir / "split_model"

    sim = MFSimulation.load(sim_ws=sim_path)
    sim.set_sim_path(function_tmpdir)
    sim.write_simulation()
    sim.run_simulation()

    gwf = sim.get_model()
    modelgrid = gwf.modelgrid

    array = np.ones((modelgrid.nrow, modelgrid.ncol), dtype=int)
    ncol = 1
    for row in range(modelgrid.nrow):
        if row != 0 and row % 2 == 0:
            ncol += 1
        array[row, ncol:] = 100

    mfsplit = Mf6Splitter(sim)
    new_sim = mfsplit.split_model(array)

    new_sim.set_sim_path(split_path)
    new_sim.write_simulation()
    new_sim.run_simulation()

    original_heads = gwf.output.head().get_alldata()[-1]

    ml0 = new_sim.get_model("freyberg_001")
    ml1 = new_sim.get_model("freyberg_100")

    heads0 = ml0.output.head().get_alldata()[-1]
    heads1 = ml1.output.head().get_alldata()[-1]

    new_heads = mfsplit.reconstruct_array({1: heads0, 100: heads1})

    err_msg = "Heads from original and split models do not match"
    np.testing.assert_allclose(new_heads, original_heads, err_msg=err_msg)

    # test that line length is ncol for each model....
    ll_dict = {
        split_path / "freyberg_001.npf": ml0.dis.ncol.get_data(),
        split_path / "freyberg_100.npf": ml1.dis.ncol.get_data(),
    }
    for f, ncol in ll_dict.items():
        with open(f) as foo:
            while "internal" not in foo.readline().lower():
                continue

            line = foo.readline().strip()
            tmp = line.split()
            if len(tmp) != ncol:
                raise AssertionError("Array column length is not equal to ncol")


@requires_exe("mf6")
def test_vertex_model_splitter(function_tmpdir):
    sim_path = get_example_data_path() / "mf6" / "test003_gwftri_disv"

    sim = MFSimulation.load(sim_ws=sim_path)
    sim.set_sim_path(function_tmpdir)
    sim.write_simulation()
    sim.run_simulation()

    gwf = sim.get_model()
    modelgrid = gwf.modelgrid

    array = np.zeros((modelgrid.ncpl,), dtype=int)
    array[0:85] = 1

    mfsplit = Mf6Splitter(sim)
    new_sim = mfsplit.split_model(array)

    new_sim.set_sim_path(function_tmpdir / "split_model")
    new_sim.write_simulation()
    new_sim.run_simulation()

    original_heads = np.squeeze(gwf.output.head().get_alldata()[-1])

    ml0 = new_sim.get_model("gwf_1_0")
    ml1 = new_sim.get_model("gwf_1_1")
    heads0 = ml0.output.head().get_alldata()[-1]
    heads1 = ml1.output.head().get_alldata()[-1]

    new_heads = mfsplit.reconstruct_array({0: heads0, 1: heads1})

    err_msg = "Heads from original and split models do not match"
    np.testing.assert_allclose(
        new_heads, original_heads, rtol=0.002, atol=0.01, err_msg=err_msg
    )


@requires_exe("mf6")
def test_unstructured_model_splitter(function_tmpdir):
    sim_path = get_example_data_path() / "mf6" / "test006_gwf3"

    sim = MFSimulation.load(sim_ws=sim_path)
    sim.set_sim_path(function_tmpdir)
    sim.write_simulation()
    sim.run_simulation()

    gwf = sim.get_model()
    modelgrid = gwf.modelgrid

    array = np.zeros((modelgrid.nnodes,), dtype=int)
    array[65:] = 1

    mfsplit = Mf6Splitter(sim)
    new_sim = mfsplit.split_model(array)

    new_sim.set_sim_path(function_tmpdir / "split_model")
    new_sim.write_simulation()
    new_sim.run_simulation()

    original_heads = np.squeeze(gwf.output.head().get_alldata()[-1])

    ml0 = new_sim.get_model("gwf_1_0")
    ml1 = new_sim.get_model("gwf_1_1")
    heads0 = ml0.output.head().get_alldata()[-1]
    heads1 = ml1.output.head().get_alldata()[-1]

    new_heads = mfsplit.reconstruct_array({0: heads0, 1: heads1})

    err_msg = "Heads from original and split models do not match"
    np.testing.assert_allclose(new_heads, original_heads, err_msg=err_msg)


@requires_exe("mf6")
@pytest.mark.slow
def test_model_with_lak_sfr_mvr(function_tmpdir):
    sim_path = get_example_data_path() / "mf6" / "test045_lake2tr"

    sim = MFSimulation.load(sim_ws=sim_path)
    sim.set_sim_path(function_tmpdir)
    sim.write_simulation()
    sim.run_simulation()

    gwf = sim.get_model()
    modelgrid = gwf.modelgrid

    array = np.zeros((modelgrid.nrow, modelgrid.ncol), dtype=int)
    array[0:14, :] = 1

    mfsplit = Mf6Splitter(sim)
    new_sim = mfsplit.split_model(array)

    new_sim.set_sim_path(function_tmpdir / "split_model")
    new_sim.write_simulation()
    new_sim.run_simulation()

    original_heads = gwf.output.head().get_alldata()[-1]

    ml0 = new_sim.get_model("lakeex2a_0")
    ml1 = new_sim.get_model("lakeex2a_1")
    heads0 = ml0.output.head().get_alldata()[-1]
    heads1 = ml1.output.head().get_alldata()[-1]

    new_heads = mfsplit.reconstruct_array({0: heads0, 1: heads1})

    err_msg = "Heads from original and split models do not match"
    np.testing.assert_allclose(new_heads, original_heads, err_msg=err_msg)


@requires_exe("mf6")
def test_hfb_model_splitter(function_tmpdir):
    nlay, nrow, ncol = 3, 10, 10

    sim = flopy.mf6.MFSimulation(sim_name="hfb", sim_ws=function_tmpdir, exe_name="mf6")
    flopy.mf6.ModflowTdis(sim)
    flopy.mf6.ModflowIms(
        sim, complexity="simple", outer_dvclose=1e-9, inner_dvclose=1e-10
    )
    gwf = flopy.mf6.ModflowGwf(sim, modelname="hfb", save_flows=True)
    flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delr=100.0,
        delc=100.0,
        top=30.0,
        botm=[20.0, 10.0, 0.0],
    )
    flopy.mf6.ModflowGwfnpf(gwf, k=1.0)
    flopy.mf6.ModflowGwfic(gwf, strt=25.0)
    chd = [[(0, i, 0), 25.0] for i in range(nrow)]
    chd += [[(0, i, ncol - 1), 20.0] for i in range(nrow)]
    flopy.mf6.ModflowGwfchd(gwf, stress_period_data=chd)

    # four barriers forming a plus on the corner shared by the cells
    # (4, 4), (4, 5), (5, 4), and (5, 5): two between east west neighbors
    # and two between north south neighbors
    hfb = [
        [(0, 4, 4), (0, 4, 5), 1e-5],  # east west, north of the corner
        [(0, 5, 4), (0, 5, 5), 1e-5],  # east west, south of the corner
        [(0, 4, 4), (0, 5, 4), 1e-5],  # north south, west of the corner
        [(0, 4, 5), (0, 5, 5), 1e-5],  # north south, east of the corner
    ]
    # a barrier on a vertical connection, which the splitter never divides
    # because both of its cells are in the same stack
    hfb += [[(0, i, j), (1, i, j), 1e-5] for i in range(3) for j in range(7, 10)]
    flopy.mf6.ModflowGwfhfb(gwf, stress_period_data={0: hfb})
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="hfb.hds", saverecord=[("HEAD", "ALL")])
    sim.write_simulation()
    sim.run_simulation()

    original_heads = gwf.output.head().get_alldata()[-1]

    # split away from every barrier
    array = np.zeros((nrow, ncol), dtype=int)
    array[:, 7:] = 1

    mfsplit = Mf6Splitter(sim)
    new_sim = mfsplit.split_model(array)
    new_sim.set_sim_path(function_tmpdir / "split_model")
    new_sim.write_simulation()
    new_sim.run_simulation()

    heads = {}
    nbarrier = 0
    for mkey in (0, 1):
        ml = new_sim.get_model(f"hfb_{mkey}")
        pkg = ml.get_package("hfb")
        if pkg is None:
            raise AssertionError(f"Model {mkey} has no HFB package")

        nbarrier += len(pkg.stress_period_data.get_data(0))
        heads[mkey] = ml.output.head().get_alldata()[-1]

    if nbarrier != len(hfb):
        raise AssertionError(
            f"Split models have {nbarrier} barriers, expected {len(hfb)}"
        )

    new_heads = mfsplit.reconstruct_array(heads)

    err_msg = "Heads from original and split models do not match"
    np.testing.assert_allclose(new_heads, original_heads, atol=1e-6, err_msg=err_msg)

    # a barrier cannot be split, both of its cells must be in one model.
    # splitting on the column the plus straddles cuts its east west barriers
    # and splitting on the row cuts its north south barriers
    for axis in (0, 1):
        sim = MFSimulation.load(sim_ws=function_tmpdir)
        array = np.zeros((nrow, ncol), dtype=int)
        if axis == 0:
            array[5:, :] = 1
        else:
            array[:, 5:] = 1

        mfsplit = Mf6Splitter(sim)
        with pytest.raises(AssertionError, match="split along faults"):
            mfsplit.split_model(array)


@requires_exe("mf6")
@requires_pkg("pymetis")
@pytest.mark.slow
def test_metis_splitting_with_lak_sfr(function_tmpdir):
    sim_path = get_example_data_path() / "mf6" / "test045_lake2tr"

    sim = MFSimulation.load(sim_ws=sim_path)
    sim.set_sim_path(function_tmpdir)
    sim.write_simulation()
    sim.run_simulation()

    gwf = sim.get_model()

    mfsplit = Mf6Splitter(sim)
    array = mfsplit.optimize_splitting_mask(nparts=4)

    cellids = sim.get_model().lak.connectiondata.array.cellid
    cellids = [(i[1], i[2]) for i in cellids]
    cellids = tuple(zip(*cellids))
    lak_test = np.unique(array[cellids])
    if len(lak_test) > 2:
        raise AssertionError(
            "optimize_splitting_mask is not correcting for lakes properly"
        )

    counts = [np.count_nonzero(array == i) for i in np.unique(array)]
    ratio = np.max(counts) / np.mean(counts)
    if ratio > 1.05:
        raise AssertionError(
            "load balancing ratio is higher than expected, LAK_EDGE_WEIGHTS "
            "may be too low or not properly applied"
        )

    new_sim = mfsplit.split_model(array)
    new_sim.set_sim_path(function_tmpdir / "split_model")
    new_sim.write_simulation()
    new_sim.run_simulation()

    original_heads = gwf.output.head().get_alldata()[-1]

    array_dict = {}
    for model in range(4):
        ml = new_sim.get_model(f"lakeex2a_{model}")
        heads0 = ml.output.head().get_alldata()[-1]
        array_dict[model] = heads0

    new_heads = mfsplit.reconstruct_array(array_dict)

    err_msg = "Heads from original and split models do not match"
    np.testing.assert_allclose(new_heads, original_heads, err_msg=err_msg)


@requires_exe("mf6")
@requires_pkg("pymetis")
def test_metis_splitting_with_hfb(function_tmpdir):
    import pymetis

    nlay, nrow, ncol = 1, 20, 20

    sim = flopy.mf6.MFSimulation(sim_name="hfb", sim_ws=function_tmpdir, exe_name="mf6")
    flopy.mf6.ModflowTdis(sim)
    flopy.mf6.ModflowIms(
        sim, complexity="simple", outer_dvclose=1e-9, inner_dvclose=1e-10
    )
    gwf = flopy.mf6.ModflowGwf(sim, modelname="hfb", save_flows=True)
    flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delr=100.0,
        delc=100.0,
        top=10.0,
        botm=[0.0],
    )
    flopy.mf6.ModflowGwfnpf(gwf, k=1.0)
    flopy.mf6.ModflowGwfic(gwf, strt=10.0)
    chd = [[(0, i, 0), 10.0] for i in range(nrow)]
    chd += [[(0, i, ncol - 1), 1.0] for i in range(nrow)]
    flopy.mf6.ModflowGwfchd(gwf, stress_period_data=chd)

    # two barriers that a partition would otherwise be free to cut
    hfb = [[(0, i, 6), (0, i, 7), 1e-5] for i in range(nrow)]
    hfb += [[(0, 9, j), (0, 10, j), 1e-5] for j in range(ncol)]
    flopy.mf6.ModflowGwfhfb(gwf, stress_period_data={0: hfb})
    flopy.mf6.ModflowGwfoc(gwf, head_filerecord="hfb.hds", saverecord=[("HEAD", "ALL")])
    sim.write_simulation()
    sim.run_simulation()

    original_heads = gwf.output.head().get_alldata()[-1]

    mfsplit = Mf6Splitter(sim)
    array = mfsplit.optimize_splitting_mask(
        nparts=4, options=pymetis.Options(seed=42, contig=1)
    )

    # a barrier must lie within one model, not on a model boundary
    membership = array.ravel()
    for recarray in gwf.get_package("hfb").stress_period_data.data.values():
        _, nodes1 = mfsplit._cellid_to_layer_node(recarray.cellid1)
        _, nodes2 = mfsplit._cellid_to_layer_node(recarray.cellid2)
        if not np.array_equal(membership[nodes1], membership[nodes2]):
            raise AssertionError("A horizontal flow barrier was split")

    new_sim = mfsplit.split_model(array)
    new_sim.set_sim_path(function_tmpdir / "split_model")
    new_sim.write_simulation()
    new_sim.run_simulation()

    heads = {}
    for mkey in np.unique(membership):
        ml = new_sim.get_model(f"hfb_{mkey}")
        heads[mkey] = ml.output.head().get_alldata()[-1]

    new_heads = mfsplit.reconstruct_array(heads)

    err_msg = "Heads from original and split models do not match"
    np.testing.assert_allclose(new_heads, original_heads, atol=1e-6, err_msg=err_msg)


@requires_exe("mf6")
@requires_pkg("pymetis")
@requires_pkg("h5py")
def test_save_load_node_mapping_structured(function_tmpdir):
    import pymetis

    sim_path = get_example_data_path() / "mf6-freyberg"
    new_sim_path = function_tmpdir / "mf6-freyberg/split_model"
    hdf_file = new_sim_path / "node_map.hdf5"
    nparts = 5

    sim = MFSimulation.load(sim_ws=sim_path)
    sim.set_sim_path(function_tmpdir)
    sim.write_simulation()
    sim.run_simulation()

    original_heads = sim.get_model().output.head().get_alldata()[-1]

    mfsplit = Mf6Splitter(sim)
    array = mfsplit.optimize_splitting_mask(
        nparts=nparts, active_only=True, options=pymetis.Options(seed=42, contig=1)
    )
    new_sim = mfsplit.split_model(array)
    new_sim.set_sim_path(new_sim_path)
    new_sim.write_simulation()
    new_sim.run_simulation()
    original_node_map = mfsplit._node_map_arr

    mfsplit.save_node_mapping(hdf_file)

    new_sim2 = MFSimulation.load(sim_ws=new_sim_path)

    mfsplit2 = Mf6Splitter.load_node_mapping(hdf_file)
    saved_node_map = mfsplit2._node_map_arr

    np.testing.assert_allclose(
        original_node_map,
        saved_node_map,
        err_msg="Node map read/write not returning proper values",
    )

    array_dict = {}
    for model in range(nparts):
        ml = new_sim2.get_model(f"freyberg_{model}")
        heads0 = ml.output.head().get_alldata()[-1]
        array_dict[model] = heads0

    new_heads = mfsplit2.reconstruct_array(array_dict)
    err_msg = "Heads from original and split models do not match"
    original_heads[sim.get_model().modelgrid.idomain == 0] = 0
    np.testing.assert_allclose(new_heads, original_heads, err_msg=err_msg)


@requires_exe("mf6")
@requires_pkg("h5py")
def test_save_load_node_mapping_vertex(function_tmpdir):
    sim_path = get_example_data_path() / "mf6" / "test003_gwftri_disv"
    new_sim_path = function_tmpdir / "split_model"
    hdf_file = new_sim_path / "vertex_node_map.hdf5"
    sim = MFSimulation.load(sim_ws=sim_path)
    sim.set_sim_path(function_tmpdir)
    sim.write_simulation()
    sim.run_simulation()

    gwf = sim.get_model()
    modelgrid = gwf.modelgrid

    array = np.zeros((modelgrid.ncpl,), dtype=int)
    array[0:85] = 1

    mfsplit = Mf6Splitter(sim)
    new_sim = mfsplit.split_model(array)

    new_sim.set_sim_path(new_sim_path)
    new_sim.write_simulation()
    new_sim.run_simulation()
    mfsplit.save_node_mapping(hdf_file)

    original_heads = np.squeeze(gwf.output.head().get_alldata()[-1])

    ml0 = new_sim.get_model("gwf_1_0")
    ml1 = new_sim.get_model("gwf_1_1")
    heads0 = ml0.output.head().get_alldata()[-1]
    heads1 = ml1.output.head().get_alldata()[-1]

    mfsplit2 = Mf6Splitter.load_node_mapping(hdf_file)

    new_heads = mfsplit2.reconstruct_array({0: heads0, 1: heads1})

    err_msg = "Heads from original and split models do not match"
    np.testing.assert_allclose(
        new_heads, original_heads, rtol=0.002, atol=0.01, err_msg=err_msg
    )


@requires_exe("mf6")
@requires_pkg("h5py")
def test_save_load_node_mapping_unstructured(function_tmpdir):
    sim_path = get_example_data_path() / "mf6" / "test006_gwf3"
    new_sim_path = function_tmpdir / "split_model"
    hdf_file = new_sim_path / "unstruct_node_mapping.hdf5"

    sim = MFSimulation.load(sim_ws=sim_path)
    sim.set_sim_path(function_tmpdir)
    sim.write_simulation()
    sim.run_simulation()

    gwf = sim.get_model()
    modelgrid = gwf.modelgrid

    array = np.zeros((modelgrid.nnodes,), dtype=int)
    array[65:] = 1

    mfsplit = Mf6Splitter(sim)
    new_sim = mfsplit.split_model(array)

    new_sim.set_sim_path(new_sim_path)
    new_sim.write_simulation()
    new_sim.run_simulation()
    mfsplit.save_node_mapping(hdf_file)

    original_heads = np.squeeze(gwf.output.head().get_alldata()[-1])

    ml0 = new_sim.get_model("gwf_1_0")
    ml1 = new_sim.get_model("gwf_1_1")
    heads0 = ml0.output.head().get_alldata()[-1]
    heads1 = ml1.output.head().get_alldata()[-1]

    mfsplit2 = Mf6Splitter.load_node_mapping(hdf_file)
    new_heads = mfsplit2.reconstruct_array({0: heads0, 1: heads1})

    err_msg = "Heads from original and split models do not match"
    np.testing.assert_allclose(new_heads, original_heads, err_msg=err_msg)


@requires_pkg("h5py")
def test_save_node_mapping_with_boundnames(function_tmpdir):
    # regression test for https://github.com/modflowpy/flopy/issues/2735
    # boundnames in stress packages were being inserted into _node_map,
    # causing save_node_mapping to fail with ValueError on int() conversion
    sim = flopy.mf6.MFSimulation(sim_name="test", sim_ws=str(function_tmpdir))
    flopy.mf6.ModflowTdis(sim)
    flopy.mf6.ModflowIms(sim)
    gwf = flopy.mf6.ModflowGwf(sim, modelname="test")
    flopy.mf6.ModflowGwfdis(gwf, nlay=1, nrow=10, ncol=10, top=10, botm=0)
    flopy.mf6.ModflowGwfic(gwf, strt=10)
    flopy.mf6.ModflowGwfnpf(gwf)
    flopy.mf6.ModflowGwfwel(
        gwf,
        stress_period_data={0: [((0, 2, 2), -1.0, "my_well")]},
        boundnames=True,
    )

    array = np.zeros((10, 10), dtype=int)
    array[:, 5:] = 1
    mfsplit = Mf6Splitter(sim)
    mfsplit.split_model(array)

    hdf_file = function_tmpdir / "node_map.hdf5"
    mfsplit.save_node_mapping(hdf_file)
    assert hdf_file.exists()


def test_control_records(function_tmpdir):
    nrow = 10
    ncol = 10
    nper = 3

    # create base simulation
    full_ws = function_tmpdir / "full"
    full_ws.mkdir()
    with set_dir(full_ws):
        sim = flopy.mf6.MFSimulation(full_ws)
        ims = flopy.mf6.ModflowIms(sim, complexity="SIMPLE")

        tdis = flopy.mf6.ModflowTdis(
            sim,
            nper=nper,
            perioddata=((1.0, 1, 1.0), (1.0, 1, 1.0), (1.0, 1, 1.0)),
        )

        gwf = flopy.mf6.ModflowGwf(sim, save_flows=True)

        botm2 = np.ones((nrow, ncol)) * 20
        dis = flopy.mf6.ModflowGwfdis(
            gwf,
            nlay=2,
            nrow=nrow,
            ncol=ncol,
            delr=1,
            delc=1,
            top=35,
            botm=[30, botm2],
            idomain=1,
        )

        ic = flopy.mf6.ModflowGwfic(gwf, strt=32)
        npf = flopy.mf6.ModflowGwfnpf(
            gwf,
            k=[
                1.0,
                {
                    "data": np.ones((10, 10)) * 0.75,
                    "filename": "k.l2.txt",
                    "iprn": 1,
                    "factor": 1,
                },
            ],
            k33=[
                np.ones((nrow, ncol)),
                {
                    "data": np.ones((nrow, ncol)) * 0.5,
                    "filename": "k33.l2.bin",
                    "iprn": 1,
                    "factor": 1,
                    "binary": True,
                },
            ],
        )

        wel_rec = [
            ((0, 4, 5), -10),
        ]

        spd = {
            0: wel_rec,
            1: {"data": wel_rec, "filename": "wel.1.txt"},
            2: {"data": wel_rec, "filename": "wel.2.bin", "binary": True},
        }

        wel = flopy.mf6.ModflowGwfwel(gwf, stress_period_data=spd)

        chd_rec = []
        for cond, j in ((30, 0), (22, 9)):
            for i in range(10):
                chd_rec.append(((0, i, j), cond))

        chd = flopy.mf6.ModflowGwfchd(gwf, stress_period_data={0: chd_rec})

    # define splitting array
    arr = np.zeros((10, 10), dtype=int)
    arr[0:5, :] = 1

    # split
    split_ws = function_tmpdir / "split"
    split_ws.mkdir()
    with set_dir(split_ws):
        mfsplit = flopy.mf6.utils.Mf6Splitter(sim)
        new_sim = mfsplit.split_model(arr, split_ws)

    ml1 = new_sim.get_model("model_1")

    kls = ml1.npf.k._data_storage.layer_storage.multi_dim_list
    if kls[0].data_storage_type.value != 2:
        raise AssertionError("Constants not being preserved for MFArray")

    if kls[1].data_storage_type.value != 3 or kls[1].binary:
        raise AssertionError("External ascii files not being preserved for MFArray")

    k33ls = ml1.npf.k33._data_storage.layer_storage.multi_dim_list
    if k33ls[1].data_storage_type.value != 3 or not k33ls[1].binary:
        raise AssertionError("Binary file input not being preserved for MFArray")

    spd_ls1 = ml1.wel.stress_period_data.get_record(1)
    spd_ls2 = ml1.wel.stress_period_data.get_record(2)

    if spd_ls1["filename"] is None or spd_ls1["binary"]:
        raise AssertionError("External ascii files not being preserved for MFList")

    if spd_ls2["filename"] is None or not spd_ls2["binary"]:
        raise AssertionError(
            "External binary file input not being preserved for MFList"
        )


@requires_exe("mf6")
def test_empty_packages(function_tmpdir):
    new_sim_path = function_tmpdir / "split_model"

    sim = flopy.mf6.MFSimulation(sim_ws=new_sim_path)
    ims = flopy.mf6.ModflowIms(sim, print_option="all", complexity="simple")
    tdis = flopy.mf6.ModflowTdis(sim)

    nrow, ncol = 1, 14
    base_name = "sfr01gwfgwf"
    gwf = flopy.mf6.ModflowGwf(sim, modelname=base_name, save_flows=True)
    dis = flopy.mf6.ModflowGwfdis(gwf, nrow=1, ncol=14, top=0.0, botm=-1.0)
    npf = flopy.mf6.ModflowGwfnpf(
        gwf,
        save_flows=True,
        save_specific_discharge=True,
        icelltype=0,
        k=20.0,
        k33=20.0,
    )
    ic = flopy.mf6.ModflowGwfic(gwf, strt=0.0)
    chd = flopy.mf6.ModflowGwfchd(
        gwf,
        stress_period_data={
            0: [
                ((0, 0, 13), 0.0),
            ]
        },
    )
    wel = flopy.mf6.ModflowGwfwel(
        gwf,
        stress_period_data={
            0: [
                ((0, 0, 0), 1.0),
            ]
        },
    )

    # Build SFR records
    packagedata = [
        (0, (0, 0, 0), 1.0, 1.0, 1.0, 0.0, 0.1, 0.0, 1.0, 1, 1.0, 0),
        (1, (0, 0, 1), 1.0, 1.0, 1.0, 0.0, 0.1, 0.0, 1.0, 2, 1.0, 0),
        (2, (0, 0, 2), 1.0, 1.0, 1.0, 0.0, 0.1, 0.0, 1.0, 2, 1.0, 0),
        (3, (0, 0, 3), 1.0, 1.0, 1.0, 0.0, 0.1, 0.0, 1.0, 2, 1.0, 0),
        (4, (0, 0, 4), 1.0, 1.0, 1.0, 0.0, 0.1, 0.0, 1.0, 2, 1.0, 0),
        (5, (0, 0, 5), 1.0, 1.0, 1.0, 0.0, 0.1, 0.0, 1.0, 2, 1.0, 0),
        (6, (0, 0, 6), 1.0, 1.0, 1.0, 0.0, 0.1, 0.0, 1.0, 2, 1.0, 0),
        (7, (0, 0, 7), 1.0, 1.0, 1.0, 0.0, 0.1, 0.0, 1.0, 2, 1.0, 0),
        (8, (0, 0, 8), 1.0, 1.0, 1.0, 0.0, 0.1, 0.0, 1.0, 2, 1.0, 0),
        (9, (0, 0, 9), 1.0, 1.0, 1.0, 0.0, 0.1, 0.0, 1.0, 2, 1.0, 0),
        (10, (0, 0, 10), 1.0, 1.0, 1.0, 0.0, 0.1, 0.0, 1.0, 2, 1.0, 0),
        (11, (0, 0, 11), 1.0, 1.0, 1.0, 0.0, 0.1, 0.0, 1.0, 2, 1.0, 0),
        (12, (0, 0, 12), 1.0, 1.0, 1.0, 0.0, 0.1, 0.0, 1.0, 2, 1.0, 0),
        (13, (0, 0, 13), 1.0, 1.0, 1.0, 0.0, 0.1, 0.0, 1.0, 1, 1.0, 0),
    ]

    connectiondata = [
        (0, -1),
        (1, 0, -2),
        (2, 1, -3),
        (3, 2, -4),
        (4, 3, -5),
        (5, 4, -6),
        (6, 5, -7),
        (7, 6, -8),
        (8, 7, -9),
        (9, 8, -10),
        (10, 9, -11),
        (11, 10, -12),
        (12, 11, -13),
        (13, 12),
    ]

    sfr = flopy.mf6.ModflowGwfsfr(
        gwf,
        print_input=True,
        print_stage=True,
        print_flows=True,
        save_flows=True,
        stage_filerecord=f"{base_name}.sfr.stg",
        budget_filerecord=f"{base_name}.sfr.bud",
        nreaches=14,
        packagedata=packagedata,
        connectiondata=connectiondata,
        perioddata={
            0: [
                (0, "INFLOW", 1.0),
            ]
        },
    )

    array = np.zeros((nrow, ncol), dtype=int)
    array[0, 7:] = 1
    mfsplit = Mf6Splitter(sim)
    new_sim = mfsplit.split_model(array)

    m0 = new_sim.get_model(f"{base_name}_0")
    m1 = new_sim.get_model(f"{base_name}_1")

    assert not m0.get_package(name="chd_0"), (
        f"Empty CHD file written to {base_name}_0 model"
    )
    assert not m1.get_package(name="wel_0"), (
        f"Empty WEL file written to {base_name}_1 model"
    )

    mvr_status0 = m0.sfr.mover.array
    mvr_status1 = m0.sfr.mover.array

    assert mvr_status0 and mvr_status1, (
        "Mover status being overwritten in options splitting"
    )


def test_empty_ssm(function_tmpdir):
    nlay, nrow, ncol = 1, 1, 10
    gwfname = "gwf"
    gwtname = "gwt"

    sim = flopy.mf6.MFSimulation(sim_ws=function_tmpdir)
    flopy.mf6.ModflowIms(sim)
    flopy.mf6.ModflowTdis(sim)

    gwf = flopy.mf6.ModflowGwf(sim, modelname=gwfname)
    flopy.mf6.ModflowGwfdis(gwf, nlay=nlay, nrow=nrow, ncol=ncol)
    flopy.mf6.ModflowGwfnpf(gwf)
    flopy.mf6.ModflowGwfic(gwf, strt=1.0)
    flopy.mf6.ModflowGwfchd(
        gwf, stress_period_data=[((0, 0, 0), 1.0), ((0, 0, ncol - 1), 0.0)]
    )
    flopy.mf6.ModflowGwfwel(
        gwf,
        auxiliary=["CONCENTRATION"],
        stress_period_data=[((0, 0, 2), -1.0, 0.0)],
    )

    gwt = flopy.mf6.ModflowGwt(sim, modelname=gwtname)
    flopy.mf6.ModflowGwtdis(gwt, nlay=nlay, nrow=nrow, ncol=ncol)
    flopy.mf6.ModflowGwtic(gwt, strt=0.0)
    flopy.mf6.ModflowGwtmst(gwt, porosity=0.3)
    flopy.mf6.ModflowGwtssm(gwt, sources=[("wel", "AUX", "CONCENTRATION")])

    flopy.mf6.ModflowGwfgwt(
        sim, exgtype="GWF6-GWT6", exgmnamea=gwfname, exgmnameb=gwtname
    )

    # Split: partition 0 = cols 0-4 (contains WEL at col 2)
    #        partition 1 = cols 5-9 (no WEL)
    array = np.zeros((nrow, ncol), dtype=int)
    array[0, 5:] = 1

    mfs = Mf6Splitter(sim)
    new_sim = mfs.split_multi_model(array)

    gwt0 = new_sim.get_model(f"{gwtname}_0")
    gwt1 = new_sim.get_model(f"{gwtname}_1")

    assert gwt0.get_package("ssm") is not None
    assert gwt1.get_package("ssm") is None


@requires_exe("mf6")
def test_transient_array(function_tmpdir):
    name = "tarr"
    new_sim_path = function_tmpdir / f"{name}_split_model"
    nper = 3
    tdis_data = [
        (300000.0, 1, 1.0),
        (36500.0, 10, 1.5),
        (300000, 1, 1.0),
    ]
    nlay, nrow, ncol = 3, 21, 20
    xlen, ylen = 10000.0, 10500.0
    delc = ylen / nrow
    delr = xlen / ncol
    steady = {0: True, 2: True}
    transient = {1: True}

    sim = flopy.mf6.MFSimulation(sim_name=name, sim_ws=new_sim_path)
    ims = flopy.mf6.ModflowIms(sim, complexity="simple")
    tdis = flopy.mf6.ModflowTdis(sim, nper=nper, perioddata=tdis_data)

    gwf = flopy.mf6.ModflowGwf(
        sim,
        modelname=name,
        save_flows=True,
    )
    dis = flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delr=delr,
        delc=delc,
        top=400,
        botm=[220.0, 200.0, 0],
        length_units="meters",
    )
    npf = flopy.mf6.ModflowGwfnpf(
        gwf,
        icelltype=1,
        k=[50.0, 0.01, 200.0],
        k33=[10.0, 0.01, 20.0],
    )
    sto = flopy.mf6.ModflowGwfsto(
        gwf,
        iconvert=1,
        ss=0.0001,
        sy=0.1,
        steady_state=steady,
        transient=transient,
    )
    ic = flopy.mf6.ModflowGwfic(gwf, strt=400.0)
    oc = flopy.mf6.ModflowGwfoc(
        gwf,
        head_filerecord=f"{name}.hds",
        budget_filerecord=f"{name}.cbc",
        saverecord={0: [("head", "all"), ("budget", "all")]},
    )

    rch = flopy.mf6.ModflowGwfrcha(gwf, recharge=0.005)

    chd_spd = [(0, i, ncol - 1, 320) for i in range(nrow)]
    chd = flopy.mf6.ModflowGwfchd(
        gwf,
        stress_period_data=chd_spd,
    )

    well_spd = {
        0: [(0, 10, 9, -75000.0)],
        2: [(0, 10, 9, -75000.0), (2, 12, 4, -100000.0)],
    }
    wel = flopy.mf6.ModflowGwfwel(
        gwf,
        stress_period_data=well_spd,
    )

    sarr = np.ones((nrow, ncol), dtype=int)
    sarr[:, int(ncol / 2) :] = 2
    mfsplit = Mf6Splitter(sim)
    new_sim = mfsplit.split_model(sarr)

    for name in new_sim.model_names:
        g = new_sim.get_model(name)
        d = {}
        for key in (
            0,
            2,
        ):
            d[key] = g.sto.steady_state.get_data(key)
        assert d == steady, (
            "storage steady_state dictionary " + f"does not match for model '{name}'"
        )
        d = {}
        for key in (1,):
            d[key] = g.sto.transient.get_data(key)
        assert d == transient, (
            "storage package transient dictionary "
            + f"does not match for model '{name}'"
        )


@requires_exe("mf6")
@requires_pkg("pymetis")
def test_idomain_none(function_tmpdir):
    name = "id_test"
    sim_path = function_tmpdir
    new_sim_path = function_tmpdir / f"{name}_split_model"

    tdis_data = [
        (0.0, 1, 1.0),
        (300000.0, 1, 1.0),
        (36500.0, 10, 1.5),
        (300000, 1, 1.0),
    ]

    nper = len(tdis_data)
    nlay, nrow, ncol = 3, 21, 20
    xlen, ylen = 10000.0, 10500.0
    delc = ylen / nrow
    delr = xlen / ncol

    top = 400.0
    botm = [220.0, 200.0, 0]
    K11 = [50.0, 0.01, 200.0]
    K33 = [10.0, 0.01, 20.0]
    Ss, Sy = 0.0001, 0.1
    H_east = 320.0
    recharge = 0.005
    idomain = None

    sim = flopy.mf6.MFSimulation(sim_name=name, sim_ws=sim_path)
    tdis = flopy.mf6.ModflowTdis(
        sim, nper=nper, perioddata=tdis_data, time_units="days"
    )
    ims = flopy.mf6.ModflowIms(
        sim,
        complexity="simple",
        print_option="all",
        outer_dvclose=1e-6,
        inner_dvclose=1e-6,
    )

    gwf = flopy.mf6.ModflowGwf(sim, modelname=name, save_flows=True)
    dis = flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delr=delr,
        delc=delc,
        top=top,
        botm=botm,
        length_units="meters",
        idomain=idomain,
    )
    npf = flopy.mf6.ModflowGwfnpf(
        gwf, icelltype=1, save_specific_discharge=True, k=K11, k33=K33
    )
    sto = flopy.mf6.ModflowGwfsto(
        gwf,
        iconvert=1,
        ss=Ss,
        sy=Sy,
        steady_state={0: True, 3: True},
        transient={2: True},
    )
    ic = flopy.mf6.ModflowGwfic(gwf, strt=top)
    oc = flopy.mf6.ModflowGwfoc(
        gwf,
        head_filerecord=f"{name}.hds",
        budget_filerecord=f"{name}.cbc",
        saverecord={0: [("head", "all"), ("budget", "all")]},
    )
    rch = flopy.mf6.ModflowGwfrcha(gwf, recharge=recharge)

    chd_spd = [(0, i, ncol - 1, H_east) for i in range(nrow)]
    chd = flopy.mf6.ModflowGwfchd(gwf, stress_period_data=chd_spd)

    well_spd = {
        1: [(0, 10, 9, -75000.0)],
        2: [(0, 10, 9, -75000.0), (2, 12, 4, -100000.0)],
    }
    wel = flopy.mf6.ModflowGwfwel(gwf, stress_period_data=well_spd)
    sim.write_simulation()
    sim.run_simulation()

    ms = Mf6Splitter(sim)
    sarr = ms.optimize_splitting_mask(3)
    new_sim = ms.split_model(sarr)
    new_sim.set_sim_path(new_sim_path)
    new_sim.write_simulation()
    new_sim.run_simulation()

    kstpkper = (9, 2)
    head = gwf.output.head().get_data(kstpkper=kstpkper)
    head_dict = {}
    for idx, modelname in enumerate(new_sim.model_names):
        mnum = int(modelname.split("_")[-1])
        h = new_sim.get_model(modelname).output.head().get_data(kstpkper=kstpkper)
        head_dict[mnum] = h
    new_head = ms.reconstruct_array(head_dict)

    err_msg = "Heads from original and split models do not match"
    np.testing.assert_allclose(new_head, head, atol=1e-07, err_msg=err_msg)


@requires_exe("mf6")
def test_unstructured_complex_disu(function_tmpdir):
    sim_path = function_tmpdir
    split_sim_path = sim_path / "model_split"

    # build the simulation structure
    sim = flopy.mf6.MFSimulation(sim_ws=sim_path)
    ims = flopy.mf6.ModflowIms(sim, complexity="SIMPLE")
    tdis = flopy.mf6.ModflowTdis(sim)

    mname = "disu_model"
    gwf = flopy.mf6.ModflowGwf(sim, modelname=mname)

    # start structured and then create a USG from it
    nlay = 1
    nrow = 10
    ncol = 10
    delc = np.ones((nrow,))
    delr = np.ones((ncol,))
    top = np.ones((nrow, ncol))
    botm = np.zeros((nlay, nrow, ncol))
    idomain = np.ones(botm.shape, dtype=int)
    idomain[0, 1, 4] = 0
    idomain[0, 8, 5] = 0

    grid = flopy.discretization.StructuredGrid(
        delc=delc, delr=delr, top=top, botm=botm, idomain=idomain
    )

    # build the USG connection information
    neighbors = grid.neighbors(method="rook", reset=True)
    iac, ja, ihc, cl12, hwva, angldegx = [], [], [], [], [], []
    for cell, neigh in neighbors.items():
        iac.append(len(neigh) + 1)
        ihc.extend(
            [
                1,
            ]
            * (len(neigh) + 1)
        )
        ja.extend(
            [
                cell,
            ]
            + neigh
        )
        cl12.extend(
            [
                0,
            ]
            + [
                1,
            ]
            * len(neigh)
        )
        hwva.extend(
            [
                0,
            ]
            + [
                1,
            ]
            * len(neigh)
        )
        adx = [
            0,
        ]
        for n in neigh:
            ev = cell - n
            if ev == -1 * ncol:
                adx.append(270)
            elif ev == ncol:
                adx.append(90)
            elif ev == -1:
                adx.append(0)
            else:
                adx.append(180)
        angldegx.extend(adx)

    # build iverts and verts. Do not use shared iverts and mess with verts a
    #   tiny bit
    verts, cell2d = [], []
    xverts, yverts = grid.cross_section_vertices
    xcenters = grid.xcellcenters.ravel()
    ycenters = grid.ycellcenters.ravel()
    ivert = 0
    for cell_num, xvs in enumerate(xverts):
        if (cell_num - 3) % 10 == 0:
            xvs[2] -= 0.001
            xvs[3] -= 0.001
        yvs = yverts[cell_num]

        c2drec = [cell_num, xcenters[cell_num], ycenters[cell_num], len(xvs)]
        for ix, vert in enumerate(xvs[:-1]):
            c2drec.append(ivert)
            verts.append([ivert, vert, yvs[ix]])
            ivert += 1

        c2drec.append(c2drec[4])
        cell2d.append(c2drec)

    nodes = len(cell2d)
    nja = len(ja)
    nvert = len(verts)

    dis = flopy.mf6.ModflowGwfdisu(
        gwf,
        nodes=nodes,
        nja=nja,
        nvert=nvert,
        top=np.ravel(grid.top),
        bot=np.ravel(grid.botm),
        area=np.ones((nodes,)),
        idomain=grid.idomain.ravel(),
        iac=iac,
        ja=ja,
        ihc=ihc,
        cl12=cl12,
        hwva=hwva,
        angldegx=angldegx,
        vertices=verts,
        cell2d=cell2d,
    )

    # build npf, ic, CHD, OC package
    npf = flopy.mf6.ModflowGwfnpf(gwf)
    ic = flopy.mf6.ModflowGwfic(gwf)

    spd = []
    for i in range(nrow):
        spd.append((0 + (i * 10), 0.9))
        spd.append((9 + (i * 10), 0.5))

    chd = flopy.mf6.ModflowGwfchd(gwf, stress_period_data=spd)

    spd = {0: [("HEAD", "LAST")]}
    oc = flopy.mf6.ModflowGwfoc(gwf, head_filerecord=f"{mname}.hds", saverecord=spd)

    sim.write_simulation()
    sim.run_simulation()

    heads = gwf.output.head().get_alldata()[-1]

    array = np.zeros((nrow, ncol), dtype=int)
    array[:, 5:] = 1

    mfsplit = Mf6Splitter(sim)
    new_sim = mfsplit.split_model(array)

    new_sim.set_sim_path(split_sim_path)
    new_sim.write_simulation()
    new_sim.run_simulation()

    gwf0 = new_sim.get_model(f"{mname}_0")
    gwf1 = new_sim.get_model(f"{mname}_1")

    heads0 = gwf0.output.head().get_alldata()[-1]
    heads1 = gwf1.output.head().get_alldata()[-1]

    new_heads = mfsplit.reconstruct_array({0: heads0, 1: heads1})

    diff = np.abs(heads - new_heads)
    if np.max(diff) > 1e-07:
        raise AssertionError("Reconstructed head results outside of tolerance")


@requires_exe("mf6")
@requires_pkg("affine", "pymetis", "rasterio", "scipy", "shapely")
def test_multi_model(function_tmpdir):
    from scipy.spatial import KDTree

    def string2geom(geostring, conversion=None):
        if conversion is None:
            multiplier = 1.0
        else:
            multiplier = float(conversion)
        res = []
        for line in geostring.split("\n"):
            if not any(line):
                continue
            line = line.strip()
            line = line.split(" ")
            x = float(line[0]) * multiplier
            y = float(line[1]) * multiplier
            res.append((x, y))
        return res

    sim_path = function_tmpdir
    split_sim_path = sim_path / "model_split"
    data_path = get_example_data_path()

    ascii_file = data_path / "geospatial/fine_topo.asc"
    fine_topo = flopy.utils.Raster.load(ascii_file)

    with open(data_path / "groundwater2023/geometries.yml") as foo:
        geometry = yaml.safe_load(foo)

    Lx = 180000
    Ly = 100000
    dx = 2500.0
    dy = 2500.0
    nrow = int(Ly / dy) + 1
    ncol = int(Lx / dx) + 1
    boundary = string2geom(geometry["boundary"])
    bp = np.array(boundary)

    stream_segs = (
        geometry["streamseg1"],
        geometry["streamseg2"],
        geometry["streamseg3"],
        geometry["streamseg4"],
    )
    sgs = [string2geom(sg) for sg in stream_segs]

    modelgrid = flopy.discretization.StructuredGrid(
        nlay=1,
        delr=np.full(ncol, dx),
        delc=np.full(nrow, dy),
        xoff=0.0,
        yoff=0.0,
        top=np.full((nrow, ncol), 1000.0),
        botm=np.full((1, nrow, ncol), -100.0),
    )

    ixs = flopy.utils.GridIntersect(modelgrid, rtree=True)
    result = ixs.intersect(
        [
            boundary,
        ],
        shapetype="Polygon",
        geo_dataframe=False,
    )
    r, c = list(zip(*list(result.cellids)))
    idomain = np.zeros(modelgrid.shape, dtype=int)
    idomain[:, r, c] = 1
    modelgrid._idomain = idomain

    top = fine_topo.resample_to_grid(
        modelgrid,
        band=fine_topo.bands[0],
        method="linear",
        extrapolate_edges=True,
    )
    modelgrid._top = top

    # intersect stream segments
    cellids = []
    lengths = []
    for sg in stream_segs:
        sg = string2geom(sg)
        v = ixs.intersect(
            sg,
            shapetype="LineString",
            sort_by_cellid=True,
            geo_dataframe=False,
        )
        cellids += v["cellids"].tolist()
        lengths += v["lengths"].tolist()

    r, c = list(zip(*cellids))
    idomain[:, r, c] = 2
    modelgrid._idomain = idomain

    nlay = 5
    dv0 = 5.0
    hyd_cond = 10.0
    hk = np.full((nlay, nrow, ncol), hyd_cond)
    hk[1, :, 25:] = hyd_cond * 0.001
    hk[3, :, 10:] = hyd_cond * 0.00005

    # drain leakage
    leakance = hyd_cond / (0.5 * dv0)

    drn_data = []
    for cellid, length in zip(cellids, lengths):
        x = modelgrid.xcellcenters[cellid]
        width = 5.0 + (14.0 / Lx) * (Lx - x)
        conductance = leakance * length * width
        if not isinstance(cellid, tuple):
            cellid = (cellid,)
        drn_data.append((0, *cellid, top[cellid], conductance))

    discharge_data = []
    area = dx * dy
    for r in range(nrow):
        for c in range(ncol):
            if idomain[0, r, c] == 1:
                conductance = leakance * area
                discharge_data.append((0, r, c, top[r, c] - 0.5, conductance, 1.0))

    topc = np.zeros((nlay, nrow, ncol), dtype=float)
    botm = np.zeros((nlay, nrow, ncol), dtype=float)
    topc[0] = modelgrid.top.copy()
    botm[0] = topc[0] - dv0
    for idx in range(1, nlay):
        dv0 *= 1.5
        topc[idx] = botm[idx - 1]
        botm[idx] = topc[idx] - dv0

    strt = np.tile([modelgrid.top], (nlay, 1, 1))
    idomain = np.tile(
        [
            modelgrid.idomain[0],
        ],
        (5, 1, 1),
    )

    # setup recharge
    dist_from_riv = 10000.0

    grid_xx = modelgrid.xcellcenters
    grid_yy = modelgrid.ycellcenters
    riv_idxs = np.array(cellids)
    riv_xx = grid_xx[riv_idxs[:, 0], riv_idxs[:, 1]]
    riv_yy = grid_yy[riv_idxs[:, 0], riv_idxs[:, 1]]

    river_xy = np.column_stack((riv_xx.ravel(), riv_yy.ravel()))
    grid_xy = np.column_stack((grid_xx.ravel(), grid_yy.ravel()))
    tree = KDTree(river_xy)
    distance, index = tree.query(grid_xy)

    index2d = index.reshape(nrow, ncol)
    distance2d = distance.reshape(nrow, ncol)

    mountain_array = np.asarray(distance2d > dist_from_riv).nonzero()
    mountain_idxs = np.array(list(zip(mountain_array[0], mountain_array[1])))

    valley_array = np.asarray(distance2d <= dist_from_riv).nonzero()
    valley_idxs = np.array(list(zip(valley_array[0], valley_array[1])))

    max_recharge = 0.0001

    rch_orig = max_recharge * np.ones((nrow, ncol))

    rch_mnt = np.zeros((nrow, ncol))
    for idx in mountain_idxs:
        rch_mnt[idx[0], idx[1]] = max_recharge

    rch_val = np.zeros((nrow, ncol))
    for idx in valley_idxs:
        rch_val[idx[0], idx[1]] = max_recharge

    sim = flopy.mf6.MFSimulation(
        sim_ws=sim_path,
        exe_name="mf6",
        memory_print_option="summary",
    )

    nper = 10
    nsteps = 1
    year = 365.25
    dt = 1000 * year
    tdis = flopy.mf6.ModflowTdis(
        sim, nper=nper, perioddata=nper * [(nsteps * dt, nsteps, 1.0)]
    )

    gwfname = "gwf"

    imsgwf = flopy.mf6.ModflowIms(
        sim,
        complexity="simple",
        print_option="SUMMARY",
        linear_acceleration="bicgstab",
        outer_maximum=1000,
        inner_maximum=100,
        outer_dvclose=1e-4,
        inner_dvclose=1e-5,
        preconditioner_levels=2,
        relaxation_factor=0.0,
        filename=f"{gwfname}.ims",
    )

    gwf = flopy.mf6.ModflowGwf(
        sim,
        modelname=gwfname,
        print_input=False,
        save_flows=True,
        newtonoptions="NEWTON UNDER_RELAXATION",
    )

    dis = flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delr=dx,
        delc=dy,
        idomain=idomain,
        top=modelgrid.top,
        botm=botm,
        xorigin=0.0,
        yorigin=0.0,
    )

    ic = flopy.mf6.ModflowGwfic(gwf, strt=strt)

    npf = flopy.mf6.ModflowGwfnpf(
        gwf,
        save_specific_discharge=True,
        icelltype=1,
        k=hk,
    )

    sto = flopy.mf6.ModflowGwfsto(
        gwf,
        save_flows=True,
        iconvert=1,
        ss=0.00001,
        sy=0.35,
        steady_state={0: True, 1: False},
        transient={0: False, 1: True},
    )

    rch0 = flopy.mf6.ModflowGwfrcha(
        gwf,
        pname="rch_original",
        recharge={0: rch_orig, 1: 0.0},
        filename="gwf_original.rch",
    )

    rch1 = flopy.mf6.ModflowGwfrcha(
        gwf,
        pname="rch_mountain",
        recharge={1: rch_mnt},
        auxiliary="CONCENTRATION",
        aux={1: 1.0},
        filename="gwf_mountain.rch",
    )

    rch2 = flopy.mf6.ModflowGwfrcha(
        gwf,
        pname="rch_valley",
        recharge={1: rch_val},
        auxiliary="CONCENTRATION",
        aux={1: 1.0},
        filename="gwf_valley.rch",
    )

    drn = flopy.mf6.ModflowGwfdrn(
        gwf,
        stress_period_data=drn_data,
        pname="river",
        filename=f"{gwfname}_riv.drn",
    )

    drn_gwd = flopy.mf6.ModflowGwfdrn(
        gwf,
        auxiliary=["depth"],
        auxdepthname="depth",
        stress_period_data=discharge_data,
        pname="gwd",
        filename=f"{gwfname}_gwd.drn",
    )

    wel_spd = {0: [[4, 20, 30, 0.0], [2, 20, 60, 0.0], [2, 30, 50, 0.0]]}

    wel = flopy.mf6.ModflowGwfwel(
        gwf,
        print_input=False,
        print_flows=False,
        stress_period_data=wel_spd,
    )

    oc = flopy.mf6.ModflowGwfoc(
        gwf,
        head_filerecord=f"{gwf.name}.hds",
        budget_filerecord=f"{gwf.name}.cbc",
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
        printrecord=[("BUDGET", "ALL")],
    )

    sim.register_ims_package(imsgwf, [gwf.name])

    def build_gwt_model(sim, gwtname, rch_package):
        conc_start = 0.0
        diffc = 0.0
        alphal = 0.1
        porosity = 0.35
        gwf = sim.get_model("gwf")
        modelgrid = gwf.modelgrid

        gwt = flopy.mf6.ModflowGwt(
            sim,
            modelname=gwtname,
            print_input=False,
            save_flows=True,
        )

        nlay, nrow, ncol = modelgrid.shape

        dis = flopy.mf6.ModflowGwtdis(
            gwt,
            nlay=nlay,
            nrow=nrow,
            ncol=ncol,
            delr=dx,
            delc=dy,
            idomain=modelgrid.idomain,
            top=modelgrid.top,
            botm=botm,
            xorigin=0.0,
            yorigin=0.0,
        )

        # initial conditions
        ic = flopy.mf6.ModflowGwtic(gwt, strt=conc_start, filename=f"{gwtname}.ic")

        # advection
        adv = flopy.mf6.ModflowGwtadv(gwt, scheme="tvd", filename=f"{gwtname}.adv")

        # dispersion
        dsp = flopy.mf6.ModflowGwtdsp(
            gwt,
            diffc=diffc,
            alh=alphal,
            alv=alphal,
            ath1=0.0,
            atv=0.0,
            filename=f"{gwtname}.dsp",
        )

        # mass storage and transfer
        mst = flopy.mf6.ModflowGwtmst(gwt, porosity=porosity, filename=f"{gwtname}.mst")

        # sources
        sourcerecarray = [
            (rch_package, "AUX", "CONCENTRATION"),
        ]
        ssm = flopy.mf6.ModflowGwtssm(
            gwt, sources=sourcerecarray, filename=f"{gwtname}.ssm"
        )

        # output control
        oc = flopy.mf6.ModflowGwtoc(
            gwt,
            budget_filerecord=f"{gwtname}.cbc",
            concentration_filerecord=f"{gwtname}.ucn",
            saverecord=[("CONCENTRATION", "ALL"), ("BUDGET", "ALL")],
        )

        return gwt

    imsgwt = flopy.mf6.ModflowIms(
        sim,
        complexity="complex",
        print_option="SUMMARY",
        linear_acceleration="bicgstab",
        outer_maximum=1000,
        inner_maximum=100,
        outer_dvclose=1e-4,
        inner_dvclose=1e-5,
        filename="gwt.ims",
    )

    gwt_mnt = build_gwt_model(sim, "gwt_mnt", "rch_mountain")
    sim.register_ims_package(imsgwt, [gwt_mnt.name])

    gwt_val = build_gwt_model(sim, "gwt_val", "rch_valley")
    sim.register_ims_package(imsgwt, [gwt_val.name])

    gwfgwt = flopy.mf6.ModflowGwfgwt(
        sim,
        exgtype="GWF6-GWT6",
        exgmnamea=gwfname,
        exgmnameb=gwt_mnt.name,
        filename="gwfgwt_mnt.exg",
    )

    gwfgwt = flopy.mf6.ModflowGwfgwt(
        sim,
        exgtype="GWF6-GWT6",
        exgmnamea=gwfname,
        exgmnameb=gwt_val.name,
        filename="gwfgwt_val.exg",
    )

    sim.write_simulation()
    sim.run_simulation()

    nparts = 2
    mfs = Mf6Splitter(sim)
    array = mfs.optimize_splitting_mask(nparts)
    new_sim = mfs.split_multi_model(array)
    new_sim.set_sim_path(split_sim_path)
    new_sim.write_simulation()
    new_sim.run_simulation()

    # compare results for each of the models
    splits = range(nparts)
    for name in sim.model_names:
        gwm = sim.get_model(name)
        if "concentration()" in gwm.output.methods():
            X = gwm.output.concentration().get_alldata()[-1]
        else:
            X = gwm.output.head().get_alldata()[-1]

        array_dict = {}
        for split in splits:
            mname = f"{name}_{split}"
            sp_gwm = new_sim.get_model(mname)
            if "concentration()" in sp_gwm.output.methods():
                X0 = sp_gwm.output.concentration().get_alldata()[-1]
            else:
                X0 = sp_gwm.output.head().get_alldata()[-1]

            array_dict[split] = X0

        X_split = mfs.reconstruct_array(array_dict)

        err_msg = f"Outputs from {name} and split model are not within tolerance"
        X_split[idomain == 0] = np.nan
        X[idomain == 0] = np.nan
        if name == "gwf":
            np.testing.assert_allclose(X, X_split, equal_nan=True, err_msg=err_msg)
        else:
            diff = np.abs(X_split - X)
            diff = np.nansum(diff)
            if diff > 10.25:
                raise AssertionError(
                    f"Difference between output arrays: "
                    f"{diff:.2f} greater than tolerance"
                )


@requires_exe("mf6")
@requires_pkg("pymetis")
def test_timeseries(function_tmpdir):
    sim = MFSimulation(
        sim_name="np001",
        sim_ws=function_tmpdir,
        continue_=True,
        memory_print_option="summary",
    )

    tdis_rc = [(6.0, 2, 1.0), (6.0, 3, 1.0)]
    tdis = flopy.mf6.ModflowTdis(sim, time_units="DAYS", nper=2, perioddata=tdis_rc)

    ims = flopy.mf6.ModflowIms(
        sim,
        print_option="ALL",
        complexity="SIMPLE",
        outer_dvclose=0.00001,
        outer_maximum=50,
        under_relaxation="NONE",
        inner_maximum=30,
        inner_dvclose=0.00001,
        linear_acceleration="CG",
        preconditioner_levels=7,
        preconditioner_drop_tolerance=0.01,
        number_orthogonalizations=2,
    )
    gwf = flopy.mf6.ModflowGwf(
        sim,
    )
    dis = flopy.mf6.ModflowGwfdis(
        gwf, nlay=1, nrow=1, ncol=10, delr=500, delc=500, top=100, botm=50
    )

    ic = flopy.mf6.ModflowGwfic(gwf, strt=95)

    npf = flopy.mf6.ModflowGwfnpf(
        gwf,
        pname="npf_1",
        save_flows=True,
        alternative_cell_averaging="logarithmic",
        icelltype=1,
        k=5.0,
    )

    oc = flopy.mf6.ModflowGwfoc(
        gwf,
        budget_filerecord=[("np001_mod 1.cbc",)],
        head_filerecord=[("np001_mod 1.hds",)],
        saverecord={
            0: [("HEAD", "ALL"), ("BUDGET", "ALL")],
            1: [("HEAD", "ALL"), ("BUDGET", "ALL")],
        },
        printrecord=[("HEAD", "ALL")],
    )

    sto = flopy.mf6.ModflowGwfsto(
        gwf, save_flows=True, iconvert=1, ss=0.000001, sy=0.15
    )

    wel = flopy.mf6.ModflowGwfwel(
        gwf,
        print_input=True,
        print_flows=True,
        save_flows=True,
        maxbound=2,
        stress_period_data={0: [(0, 0, 4, -2000.0), (0, 0, 7, -2.0)], 1: None},
    )

    tsdict = {
        "filename": "drn_ts.ts",
        "timeseries": [(0.0, 60.0), (100000.0, 60.0)],
        "time_series_namerecord": "drn_1",
        "interpolation_methodrecord": "linearend",
    }
    drn = flopy.mf6.ModflowGwfdrn(
        gwf,
        print_input=True,
        print_flows=True,
        save_flows=True,
        maxbound=1,
        timeseries=tsdict,
        stress_period_data=[((0, 0, 0), 80, "drn_1")],
    )

    spd = {0: [((0, 0, 9), 110, 90.0, 100.0, 1.0, 2.0, 3.0)]}
    riv = flopy.mf6.ModflowGwfriv(
        gwf,
        print_input=True,
        print_flows=True,
        save_flows=True,
        maxbound=1,
        auxiliary=["var1", "var2", "var3"],
        stress_period_data=spd,
    )
    sim.write_simulation()
    sim.run_simulation()

    mfs = Mf6Splitter(sim)
    mask = mfs.optimize_splitting_mask(2)
    new_sim = mfs.split_model(mask)

    new_sim.set_sim_path(function_tmpdir / "split_model")
    new_sim.write_simulation()
    success, _ = new_sim.run_simulation()

    if not success:
        raise AssertionError("Timeseries split simulation did not properly run")


def test_package_observations():
    XL = 10000
    YL = 10500
    dx = dy = 500
    nlay = 3
    nrow = int(YL / dy)
    ncol = int(XL / dx)

    delc = np.full((nrow,), dy)
    delr = np.full((ncol,), dx)

    top = np.full((nrow, ncol), 330)

    botm = np.zeros((nlay, nrow, ncol))
    botm[0] = 220
    botm[1] = 200
    botm[2] = 0

    sim = flopy.mf6.MFSimulation()
    ims = flopy.mf6.ModflowIms(sim, complexity="SIMPLE")
    tdis = flopy.mf6.ModflowTdis(sim)

    gwf = flopy.mf6.ModflowGwf(sim, modelname="ps1a_mod")

    dis = flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delr=delr,
        delc=delc,
        top=top,
        botm=botm,
        idomain=np.ones(botm.shape, dtype=int),
    )

    ic = flopy.mf6.ModflowGwfic(gwf, strt=330)

    npf = flopy.mf6.ModflowGwfnpf(
        gwf, k=[50, 0.01, 200], k33=[10, 0.01, 20], icelltype=[1, 0, 0]
    )

    # build the CHD stress period data
    records = []
    for row in range(nrow):
        rec = ((0, row, 0), 330)
        records.append(rec)

    for row in range(nrow):
        rec = ((0, row, ncol - 1), 320)
        records.append(rec)

    spd = {0: records}

    chd = flopy.mf6.ModflowGwfchd(gwf, stress_period_data=spd)

    observations = {
        "chd_obs_out.csv": [
            ("C1", "chd", (0, 4, 0)),  # 80 (end up as same)
            ("C2", "chd", (0, 16, 0)),  # 320 (end up as m2 120)
            ("R1", "chd", (0, 3, 19)),  # 79 (end up as same)
            ("R2", "chd", (0, 20, 19)),  # 419 (end up as m2 219)
        ]
    }

    # do observations on the chd package!!!!
    obs = flopy.mf6.ModflowUtlobs(
        chd,
        continuous=observations,
    )

    # now do model splitter???
    array = np.ones((nrow, ncol), dtype=int)
    split_loc = ncol // 2
    array[split_loc:, :] = 2

    mfs = flopy.mf6.utils.Mf6Splitter(sim)
    new_sim = mfs.split_model(array)

    gwf1 = new_sim.get_model("ps1a_mod_1")
    gwf2 = new_sim.get_model("ps1a_mod_2")

    obsdata1 = gwf1.obs.continuous.data["chd_obs_out_1.csv"]
    obsdata2 = gwf2.obs.continuous.data["chd_obs_out_2.csv"]

    vdict1 = {"C1": (0, 4, 0), "R1": (0, 3, 19)}
    vdict2 = {"C2": (0, 6, 0), "R2": (0, 10, 19)}

    for row in obsdata1:
        obsname = row.obsname
        cellid = row.id
        if obsname not in vdict1:
            raise AssertionError("Observations not correctly mapped to new model")

        vcid = vdict1[obsname]
        if vcid != cellid:
            raise AssertionError("Observation cellid not correctly mapped to new model")

    for row in obsdata2:
        obsname = row.obsname
        cellid = row.id
        if obsname not in vdict2:
            raise AssertionError("Observations not correctly mapped to new model")

        vcid = vdict2[obsname]
        if vcid != cellid:
            raise AssertionError("Observation cellid not correctly mapped to new model")


@requires_exe("mf6")
def test_ats(function_tmpdir):
    name = "ats_dev"

    sim = flopy.mf6.MFSimulation()
    ims = flopy.mf6.ModflowIms(sim, complexity="SIMPLE")
    tdis = flopy.mf6.ModflowTdis(
        sim,
        perioddata=[
            (100.0, 5, 1.0),
        ],
        ats_perioddata=[(0, 10.0, 1e-05, 20, 2, 10)],
    )

    gwf = flopy.mf6.ModflowGwf(sim, modelname=name)

    dx = 100
    dy = 10
    nlay = 1
    nrow = 1
    ncol = 10
    delc = np.full((nrow,), dy / nrow)
    delr = np.full((ncol,), dx / ncol)
    top = 10
    botm = 0
    idomain = np.ones((nlay, nrow, ncol), dtype=int)

    dis = flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delr=delr,
        delc=delc,
        top=top,
        botm=botm,
        idomain=idomain,
    )

    ic = flopy.mf6.ModflowGwfic(gwf, strt=top)
    npf = flopy.mf6.ModflowGwfnpf(gwf)
    chd = flopy.mf6.ModflowGwfchd(
        gwf, stress_period_data=[((0, 0, 0), 9.5), ((0, 0, 9), 7)]
    )

    budget_file = f"{name}.bud"
    head_file = f"{name}.hds"
    oc = flopy.mf6.ModflowGwfoc(
        gwf,
        budget_filerecord=budget_file,
        head_filerecord=head_file,
        saverecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
        printrecord=[("BUDGET", "ALL")],
    )

    array = np.ones((nrow, ncol), dtype=int)
    array[0, 5:] = 2

    mfs = flopy.mf6.utils.Mf6Splitter(sim)
    new_sim = mfs.split_model(array)

    new_sim.set_sim_path(function_tmpdir)
    new_sim.write_simulation()
    success, _ = new_sim.run_simulation()
    assert success


@requires_exe("mf6")
def test_reconstruct_recarray(function_tmpdir):
    sim_path = get_example_data_path() / "mf6-freyberg"
    split_path = function_tmpdir / "split_model"

    sim = MFSimulation.load(sim_ws=sim_path)
    sim.set_sim_path(function_tmpdir)
    sim.write_simulation()
    sim.run_simulation()

    gwf = sim.get_model()
    modelgrid = gwf.modelgrid

    array = np.ones((modelgrid.nrow, modelgrid.ncol), dtype=int)
    ncol = 1
    for row in range(modelgrid.nrow):
        if row != 0 and row % 2 == 0:
            ncol += 1
        array[row, ncol:] = 2

    mfsplit = Mf6Splitter(sim)
    new_sim = mfsplit.split_model(array)

    new_sim.set_sim_path(split_path)
    new_sim.write_simulation()
    new_sim.run_simulation()

    ml0 = new_sim.get_model("freyberg_1")
    ml1 = new_sim.get_model("freyberg_2")

    pkgs = ["wel", "riv", "chd"]
    d = {}

    for pkg in pkgs:
        vpak = gwf.get_package(pkg)
        vrecarray = vpak.stress_period_data.data[0]
        vrecarray.sort(axis=0)
        rarrays = {}
        for ix, model in enumerate([ml0, ml1]):
            pak = model.get_package(pkg)
            try:
                rarrays[ix + 1] = pak.stress_period_data.data[0]
            except (TypeError, AttributeError):
                pass
        recarray = mfsplit.reconstruct_recarray(rarrays)
        recarray.sort(axis=0)

        for ix, rec in enumerate(recarray):
            vrec = vrecarray[ix]
            for name in recarray.dtype.names:
                assert rec[name] == vrec[name], "Recarray reconstruction failed"


@requires_exe("mf6")
def test_fjf_obs_structured(function_tmpdir):
    sim_ws = function_tmpdir
    split_ws = function_tmpdir / "split_model"

    nlay = 1
    nrow = 10
    ncol = 10
    delc = np.full((nrow,), 10)
    delr = np.full((ncol,), 10)
    top = np.full((nrow, ncol), 50)
    botm = np.full((nlay, nrow, ncol), 0)
    idomain = np.ones(botm.shape, dtype=int)

    sim = flopy.mf6.MFSimulation(sim_ws=sim_ws)
    ims = flopy.mf6.ModflowIms(sim, complexity="SIMPLE")
    tdis = flopy.mf6.ModflowTdis(sim)

    gwf = flopy.mf6.ModflowGwf(sim)

    dis = flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delc=delc,
        delr=delr,
        top=top,
        botm=botm,
        idomain=idomain,
    )
    npf = flopy.mf6.ModflowGwfnpf(gwf, k=5, k33=1)
    ic = flopy.mf6.ModflowGwfic(gwf, strt=top - 5)

    chd_rec = [(0, i, 0, 45) for i in range(nrow)]
    ghb_rec = [(0, i, 9, 35, 25) for i in range(nrow)]
    chd = flopy.mf6.ModflowGwfchd(
        gwf, stress_period_data={0: chd_rec}, pname="chd_left"
    )
    ghb = flopy.mf6.ModflowGwfghb(
        gwf, stress_period_data={0: ghb_rec}, pname="ghb_right"
    )

    obs = flopy.mf6.ModflowUtlobs(
        gwf,
        continuous={
            "obs.csv": [
                ("faceflow1", "flow-ja-face", (0, 3, 3), (0, 3, 4)),
                ("h1", "head", (0, 3, 4)),
                ("faceflow2", "flow-ja-face", (0, 6, 6), (0, 6, 7)),
                ("h2", "head", (0, 6, 7)),
            ]
        },
    )

    sim.write_simulation()
    sim.run_simulation()

    array = np.zeros(top.shape, dtype=int)
    array[:, (ncol // 2) :] = 1
    mfs = flopy.mf6.utils.Mf6Splitter(sim)
    new_sim = mfs.split_model(array, sim_ws=split_ws)
    new_sim.write_simulation()
    success, _ = new_sim.run_simulation()
    assert success, "split model run failed, obs remapping may have failed"

    for mdl in range(2):
        obs_ra = new_sim.get_model(f"{gwf.name}_{mdl}").obs.continuous.data[
            f"obs_{mdl}.csv"
        ]
        assert len(obs_ra) == 2, "number remapped of observation records incorrect"
        id2 = obs_ra[obs_ra.obsname == f"faceflow{mdl + 1}"].id2[0]
        assert isinstance(id2, tuple), "obs id2 datatype is incorrect"

        if mdl == 0:
            v_ra = obs.continuous.data["obs.csv"]
            v_id = v_ra[v_ra.obsname == f"faceflow{mdl + 1}"].id2[0]

            assert id2 == v_id, "id2 cellid not properly set"


@requires_exe("mf6")
def test_fjf_obs_vertex(function_tmpdir):
    sim_ws = get_example_data_path() / "mf6" / "test003_gwfs_disv"
    split_ws = function_tmpdir / "split_model"

    sim = flopy.mf6.MFSimulation.load(sim_ws=sim_ws)
    sim.set_sim_path(function_tmpdir)

    gwf = sim.get_model()
    modelgrid = gwf.modelgrid
    ncpl = modelgrid.ncpl

    obs = flopy.mf6.ModflowUtlobs(
        gwf,
        continuous={
            "obs.csv": [
                ("faceflow1", "flow-ja-face", (0, 24), (0, 34)),
                ("h1", "head", (0, 34)),
                ("faceflow2", "flow-ja-face", (0, 64), (0, 74)),
                ("h2", "head", (0, 74)),
            ]
        },
    )

    sim.write_simulation()
    sim.run_simulation()

    array = np.zeros((ncpl,), dtype=int)
    array[(ncpl // 2) :] = 1

    mfs = flopy.mf6.utils.Mf6Splitter(sim)
    new_sim = mfs.split_model(array, sim_ws=split_ws)
    new_sim.write_simulation()
    success, _ = new_sim.run_simulation()
    assert success, "split model run failed, obs remapping may have failed"

    for mdl in range(2):
        obs_ra = new_sim.get_model(f"{gwf.name}_{mdl}").obs.continuous.data[
            f"obs_{mdl}.csv"
        ]
        assert len(obs_ra) == 2, "number remapped of observation records incorrect"
        id2 = obs_ra[obs_ra.obsname == f"faceflow{mdl + 1}"].id2[0]
        assert isinstance(id2, tuple), "obs id2 datatype is incorrect"

        if mdl == 0:
            v_ra = obs.continuous.data["obs.csv"]
            v_id = v_ra[v_ra.obsname == f"faceflow{mdl + 1}"].id2[0]

            assert id2 == v_id, "id2 cellid not properly set"


def test_sfr_none_cells(function_tmpdir):
    sim_ws = function_tmpdir / "sfr_none_test"
    split_ws = sim_ws / "split_model"

    # build the model
    sim = flopy.mf6.MFSimulation(sim_ws=sim_ws)
    tdis = flopy.mf6.ModflowTdis(sim, perioddata=[(365.0, 365, 1.0)])
    ims = flopy.mf6.ModflowIms(sim, complexity="SIMPLE")
    gwf = flopy.mf6.ModflowGwf(sim)

    nlay, nrow, ncol = (1, 10, 10)
    delc = np.full((nrow,), 100)
    delr = np.full((ncol,), 100)
    top = np.ones((nrow, ncol)) * np.linspace(100, 97, 10)
    botm = np.zeros((nlay, nrow, ncol))
    idomain = np.ones(botm.shape, dtype=int)

    dis = flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delr=delr,
        delc=delc,
        top=top,
        botm=botm,
        idomain=idomain,
    )

    npf = flopy.mf6.ModflowGwfnpf(gwf, icelltype=1, k=5.0, k33=1.0)

    sto = flopy.mf6.ModflowGwfsto(
        gwf,
        iconvert=1,
        ss=1e-06,
        sy=0.12,
        steady_state=[False],
        transient=[
            True,
        ],
    )

    ic = flopy.mf6.ModflowGwfic(gwf, strt=top - 10)

    recs = [(0, i, 0, 90.0) for i in range(nrow)]
    chd_l = flopy.mf6.ModflowGwfchd(gwf, stress_period_data={0: recs}, pname="chd_l")

    recs = [(0, i, 9, 85.0, 100 * 100 * 0.01) for i in range(nrow)]
    ghb_l = flopy.mf6.ModflowGwfghb(gwf, stress_period_data={0: recs}, pname="ghb_r")

    sfr_con = [
        (0, -1),
        (1, 0, -2),
        (2, 1, -3),
        (3, 2, 10, -4),
        (4, 3, -5),
        (5, 4, -6),
        (6, 5, -7),
        (7, 6, 12, -8),
        (8, 7, -9),
        (9, 8),
        (10, 11, -3),
        (11, -10),
        (12, 13, -7),
        (13, 14, -12),
        (14, -13),
    ]

    packagedata = []
    rgrd = np.round((top[0, 0] - top[0, 1]) / 100.0, 4)
    for c, cons in enumerate(sfr_con):
        ncon = len(cons) - 1
        if c < 10:
            rec = (
                c,
                (0, 4, c),
                100,
                5,
                rgrd,
                top[4, c] - 4,
                1.0,
                0.005,
                0.025,
                ncon,
                1,
                0,
            )
        elif c < 12:
            rec = (
                c,
                (-1, -1, -1),
                100,
                5,
                rgrd,
                top[4, 3],
                1.0,
                0.005,
                0.025,
                ncon,
                1,
                0,
            )
        else:
            rec = (
                c,
                (-1, -1, -1),
                100,
                5,
                rgrd,
                top[4, 7],
                1.0,
                0.005,
                0.025,
                ncon,
                1,
                0,
            )
        packagedata.append(rec)

    nreaches = len(packagedata)

    perioddata = [(0, "inflow", 100), (11, "inflow", 50), (14, "inflow", 75)]

    sfr = flopy.mf6.ModflowGwfsfr(
        gwf,
        nreaches=nreaches,
        packagedata=packagedata,
        connectiondata=sfr_con,
        perioddata={0: perioddata},
    )

    sim.write_simulation()
    sim.run_simulation()

    # split the model so each section has a connected segment
    # (multiple reaches) of SFR NONE cells
    arr = np.zeros(top.shape, dtype=int)
    arr[:, (ncol // 2) :] = 1

    mfs = Mf6Splitter(sim)
    new_sim = mfs.split_model(arr, sim_ws=split_ws)
    new_sim.write_simulation()
    new_sim.run_simulation()

    valid_nreach = [7, 8]
    sfr_none_cells = [2, 3]
    for ix in range(2):
        nreach = valid_nreach[ix]
        none_cells = sfr_none_cells[ix]
        recarray = new_sim.get_model(f"model_{ix}").sfr.packagedata.array
        assert len(recarray) == nreach, "Wrong number of SFR reaches assigned to model"

        none_cnt = 0
        for cid in recarray.cellid:
            if cid == (-1, -1, -1):
                none_cnt += 1
        assert none_cnt == none_cells, "Splitter not correctly assigning SFR None cells"


@requires_pkg("pymetis")
def test_optimal_mask_force_lak_rebalancing():
    sim_path = get_example_data_path() / "mf6" / "test045_lake2tr"

    sim = MFSimulation.load(sim_ws=sim_path)
    mfsplit = Mf6Splitter(sim)
    array = mfsplit.optimize_splitting_mask(nparts=15)

    counts = [np.count_nonzero(array == i) for i in np.unique(array)]
    ratio = np.max(counts) / np.mean(counts)
    if ratio > 1.75:
        raise AssertionError(
            "load balancing ratio is higher than expected, lak remapping "
            "rebalancing adjustments should be checked"
        )


@requires_exe("mf6")
def test_gwe_splitting(function_tmpdir):
    k1 = 8.64
    k2 = 0.000864
    nlay = 1
    nrow = 10
    ncol = 20
    icelltype = 0
    strt = 1000
    ss = 1e-3
    sy1 = 0.01
    sy2 = 0.10
    por1 = sy1
    por2 = sy2
    strt_temp = 50
    t_inj = 20
    al = 0.1
    ath = 0.01
    kts1 = 3.0
    kts2 = 1.4
    ktw = 0.58
    cps1 = 1100
    cps2 = 850
    cpw = 4180
    rhow = 1000
    rhos = 2650
    lhv = 2500
    delc = 10
    delr = 10
    scheme = "TVD"

    adj_factor = 0.3
    welq = [
        0.0,
        0.0,
        0.0,
        -9.6,
        -19.3,
        -28.9,
        -38.6,
        -48.2,
        -48.2,
        -48.2,
        -48.2,
        -48.2,
        -48.2,
        -38.6,
        -28.9,
        -19.3,
        -9.6,
        0.0,
        0.0,
        0.0,
        9.6,
        19.3,
        28.9,
        38.6,
        48.2,
        48.2,
        48.2,
        48.2,
        48.2,
        48.2,
        38.6,
        28.9,
        19.3,
        9.6,
        0.0,
        0.0,
        0.0,
    ]

    # Model timing
    #
    nper = len(welq)
    perlen = [10] * nper
    nstp = [1] * nper
    tsmult = [1.0] * nper
    unitconv = 86400

    # Solver parameters
    nouter, ninner = 200, 300
    hclose, rclose, relax = 1e-7, 1e-3, 0.97
    transient = {0: True}

    # top, botm, idomain/zns
    top = np.ones((nrow, ncol))
    botm = np.zeros((nlay, nrow, ncol))
    idomain = np.ones(botm.shape, dtype=int)
    idomain[0:4, :] = 2
    idomain[-3:, :] = 2

    name = "gwe_test"
    sim = flopy.mf6.MFSimulation(sim_ws=function_tmpdir)

    tdis_recs = list(zip(perlen, nstp, tsmult))
    tdis = flopy.mf6.ModflowTdis(sim, nper=nper, perioddata=tdis_recs)

    gwfname = f"gwf_{name}"
    gwf = flopy.mf6.ModflowGwf(
        sim,
        modelname=gwfname,
        save_flows=True,
    )

    ims = flopy.mf6.ModflowIms(
        sim,
        print_option="SUMMARY",
        complexity="SIMPLE",
        outer_dvclose=hclose,
        outer_maximum=nouter,
        under_relaxation="DBD",
        inner_maximum=ninner,
        inner_dvclose=hclose,
        rcloserecord=rclose,
        linear_acceleration="BICGSTAB",
        scaling_method="NONE",
        reordering_method="NONE",
        relaxation_factor=relax,
        filename=f"{gwfname}.ims",
    )
    sim.register_ims_package(ims, [gwf.name])

    dis = flopy.mf6.ModflowGwfdis(
        gwf,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delc=delc,
        delr=delr,
        top=top,
        botm=botm,
        idomain=idomain,
    )

    hk = np.ones(idomain.shape)
    hk[idomain == 1] = k1
    hk[idomain == 2] = k2

    npf = flopy.mf6.ModflowGwfnpf(
        gwf,
        icelltype=icelltype,
        k=hk,
        save_specific_discharge=True,
        save_saturation=True,
    )

    flopy.mf6.ModflowGwfic(gwf, strt=strt)

    sy = np.ones(idomain.shape)
    sy[idomain == 1] = sy1
    sy[idomain == 2] = sy2

    flopy.mf6.ModflowGwfsto(gwf, ss=ss, sy=sy, transient=transient)

    wel_spd = {}
    for per, q in enumerate(welq):
        recs = []
        if q > 0.0:
            q_temp = t_inj
        else:
            q_temp = 0.0

        q_adj = q * adj_factor
        for i in range(4, 7):
            recs.append([0, i, 0, q_adj, q_temp])

        wel_spd[per] = recs

    flopy.mf6.ModflowGwfwel(
        gwf,
        auxiliary="TEMPERATURE",
        save_flows=True,
        stress_period_data=wel_spd,
        pname="WEL",
    )

    head_filerecord = f"{gwfname}.hds"
    budget_filerecord = f"{gwfname}.cbc"
    flopy.mf6.ModflowGwfoc(
        gwf,
        head_filerecord=head_filerecord,
        budget_filerecord=budget_filerecord,
        saverecord=[("HEAD", "All"), ("BUDGET", "ALL")],
        printrecord=[("HEAD", "ALL"), ("BUDGET", "ALL")],
    )

    # GWE Model...
    gwe = flopy.mf6.ModflowGwe(sim, modelname=name)

    imsgwe = flopy.mf6.ModflowIms(
        sim,
        print_option="SUMMARY",
        complexity="SIMPLE",
        no_ptcrecord="all",
        linear_acceleration="bicgstab",
        scaling_method="NONE",
        reordering_method="NONE",
        outer_maximum=nouter,
        outer_dvclose=hclose * 1000,
        under_relaxation="dbd",
        under_relaxation_theta=0.7,
        under_relaxation_kappa=0.08,
        under_relaxation_gamma=0.05,
        under_relaxation_momentum=0.0,
        backtracking_number=20,
        backtracking_tolerance=2.0,
        backtracking_reduction_factor=0.2,
        backtracking_residual_limit=5.0e-4,
        inner_maximum=ninner,
        inner_dvclose=hclose * 1000,
        relaxation_factor=0.0,
        number_orthogonalizations=2,
        preconditioner_levels=8,
        preconditioner_drop_tolerance=0.001,
        rcloserecord=f"{rclose} strict",
        filename=f"{name}.ims",
    )
    sim.register_ims_package(imsgwe, [gwe.name])

    flopy.mf6.ModflowGwedis(
        gwe,
        nogrb=True,
        nlay=nlay,
        nrow=nrow,
        ncol=ncol,
        delc=delc,
        delr=delr,
        top=top,
        botm=botm,
        idomain=idomain,
    )

    flopy.mf6.ModflowGweic(gwe, strt=strt_temp)
    flopy.mf6.ModflowGweadv(gwe, scheme=scheme)

    porosity = np.ones(idomain.shape)
    porosity[idomain == 1] = por1
    porosity[idomain == 2] = por2

    hcap = np.ones(idomain.shape)
    hcap[idomain == 1] = cps1
    hcap[idomain == 2] = cps2

    flopy.mf6.ModflowGweest(
        gwe,
        porosity=porosity,
        heat_capacity_water=cpw,
        density_water=rhow,
        latent_heat_vaporization=lhv,
        heat_capacity_solid=hcap,
        density_solid=rhos,
    )

    kts = np.ones(idomain.shape)
    kts[idomain == 1] = kts1
    kts[idomain == 2] = kts2

    flopy.mf6.ModflowGwecnd(
        gwe, xt3d_off=True, alh=al, ath1=ath, ktw=ktw * unitconv, kts=kts
    )

    source_array = [("WEL", "AUX", "TEMPERATURE")]

    flopy.mf6.ModflowGwessm(gwe, sources=source_array)

    flopy.mf6.ModflowGweoc(
        gwe,
        budget_filerecord=f"{name}.cbc",
        temperature_filerecord=f"{name}.ucn",
        temperatureprintrecord=[("COLUMNS", 10, "WIDTH", 15, "DIGITS", 6, "GENERAL")],
        saverecord=[("TEMPERATURE", "ALL"), ("BUDGET", "ALL")],
        printrecord=[("TEMPERATURE", "ALL"), ("BUDGET", "ALL")],
    )

    flopy.mf6.ModflowGwfgwe(
        sim,
        exgtype="GWF6-GWE6",
        exgmnamea=gwfname,
        exgmnameb=name,
        filename=f"{name}.gwfgwe",
    )

    sim.write_simulation()
    success, buff = sim.run_simulation()
    assert success, buff

    temps = gwe.output.temperature().get_alldata()[-1]

    mfs = Mf6Splitter(sim)
    # the heat plume from the wells crosses the boundary between models 0 and 1
    arr = np.zeros((nrow, ncol), dtype=int)
    arr[:, 2:10] = 1
    arr[:, 10:] = 2
    new_sim = mfs.split_multi_model(arr, sim_ws=function_tmpdir / "split")
    new_sim.write_simulation()
    success, buff = new_sim.run_simulation()
    assert success, buff

    temp_dict = {}
    for i in range(3):
        sp_gwe = new_sim.get_model(f"{name}_{i}")
        sp_temps = sp_gwe.output.temperature().get_alldata()[-1]
        temp_dict[i] = sp_temps

    temps2 = mfs.reconstruct_array(temp_dict)

    np.testing.assert_allclose(
        temps, temps2, err_msg="temperatures are not consistent from GWE"
    )


def test_split_ats_maxats(function_tmpdir):
    nper = 4
    sim = flopy.mf6.MFSimulation(sim_ws=function_tmpdir)
    tdis = flopy.mf6.ModflowTdis(
        sim, nper=nper, perioddata=[(1.0, 1, 1.0)] + [(10.0, 10, 1.0)] * (nper - 1)
    )
    ats = [(kper, 1.0, 0.1, 5.0, 2.0, 5.0) for kper in range(1, nper)]
    tdis.ats.initialize(maxats=len(ats), perioddata=ats)
    flopy.mf6.ModflowIms(sim)
    gwf = flopy.mf6.ModflowGwf(sim, modelname="ats")
    flopy.mf6.ModflowGwfdis(gwf, nlay=1, nrow=1, ncol=10, top=10.0, botm=0.0)
    flopy.mf6.ModflowGwfic(gwf, strt=5.0)
    flopy.mf6.ModflowGwfnpf(gwf, k=1.0)
    flopy.mf6.ModflowGwfchd(
        gwf, stress_period_data=[[(0, 0, 0), 6.0], [(0, 0, 9), 4.0]]
    )

    mfs = Mf6Splitter(sim)
    new_sim = mfs.split_model(np.array([[5 * [0] + 5 * [1]]]))

    new_ats = new_sim.tdis.ats
    assert new_ats.maxats.get_data() == len(ats)
    assert len(new_ats.perioddata.get_data()) == len(ats)

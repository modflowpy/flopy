import os
from pathlib import Path

import numpy as np
import pytest
from flaky import flaky
from matplotlib import pyplot as plt
from modflow_devtools.markers import requires_exe

from autotest.conftest import get_example_data_path
from flopy.discretization import StructuredGrid, UnstructuredGrid
from flopy.mfusg import (
    MfUsg,
    MfUsgBas,
    MfUsgDisU,
    MfUsgLpf,
    MfUsgOc,
    MfUsgSms,
    MfUsgWel,
)
from flopy.modflow import (
    Modflow,
    #    ModflowBas,
    ModflowDis,
    ModflowDrn,
    ModflowGhb,
)
from flopy.plot import PlotMapView
from flopy.utils import Util2d, Util3d


@pytest.fixture
def mfusg_01A_nestedgrid_nognc_model_path(example_data_path):
    return example_data_path / "mfusg_test" / "01A_nestedgrid_nognc"


@pytest.fixture
def mfusg_rch_evt_model_path(example_data_path):
    return example_data_path / "mfusg_test" / "rch_evt_tests"


@pytest.fixture
def freyberg_usg_model_path(example_data_path):
    return example_data_path / "freyberg_usg"


@requires_exe("mfusg")
def test_usg_disu_load(function_tmpdir, mfusg_01A_nestedgrid_nognc_model_path):
    fname = mfusg_01A_nestedgrid_nognc_model_path / "flow.disu"
    assert os.path.isfile(fname), f"disu file not found {fname}"
    # Create the model
    m = MfUsg(modelname="usgload", verbose=True)

    # Load the disu file (as Path and str)
    disu = MfUsgDisU.load(fname, m)
    disu = MfUsgDisU.load(str(fname), m)
    assert isinstance(disu, MfUsgDisU)

    # Change where model files are written
    m.model_ws = function_tmpdir

    # Write the disu file
    disu.write_file()
    assert Path(function_tmpdir / f"{m.name}.{m.disu.extension[0]}").is_file()

    # Load disu file
    disu2 = MfUsgDisU.load(fname, m)
    for (key1, value1), (key2, value2) in zip(
        disu2.__dict__.items(), disu.__dict__.items()
    ):
        if isinstance(value1, (Util2d, Util3d)):
            assert np.array_equal(value1.array, value2.array)
        elif isinstance(value1, list):  # this is for the jagged _get_neighbours list
            assert np.all([np.all(v1 == v2) for v1, v2 in zip(value1, value2)])
        else:
            assert value1 == value2


@requires_exe("mfusg")
def test_usg_sms_load(function_tmpdir, mfusg_01A_nestedgrid_nognc_model_path):
    fname = mfusg_01A_nestedgrid_nognc_model_path / "flow.sms"
    assert os.path.isfile(fname), f"sms file not found {fname}"

    # Create the model
    m = MfUsg(modelname="usgload", verbose=True)

    # Load the sms file
    sms = MfUsgSms.load(fname, m)
    assert isinstance(sms, MfUsgSms)

    # Change where model files are written
    m.model_ws = function_tmpdir

    # Write the sms file
    sms.write_file()
    assert Path(function_tmpdir / f"{m.name}.{m.sms.extension[0]}").is_file()

    # Load sms file
    sms2 = MfUsgSms.load(fname, m)
    for (key1, value1), (key2, value2) in zip(
        sms2.__dict__.items(), sms.__dict__.items()
    ):
        assert value1 == value2, (
            f"key1 {key1}, value 1 {value1} != key2 {key2} value 2 {value2}"
        )


@requires_exe("mfusg")
def test_usg_model(function_tmpdir):
    mf = MfUsg(
        version="mfusg",
        structured=True,
        model_ws=function_tmpdir,
        modelname="simple",
        exe_name="mfusg",
    )
    dis = ModflowDis(mf, nlay=1, nrow=11, ncol=11)
    bas = MfUsgBas(mf)
    lpf = MfUsgLpf(mf)
    wel = MfUsgWel(mf, stress_period_data={0: [[0, 5, 5, -1.0]]})
    ghb = ModflowGhb(
        mf,
        stress_period_data={
            0: [
                [0, 0, 0, 1.0, 1000.0],
                [0, 9, 9, 0.0, 1000.0],
            ]
        },
    )
    oc = MfUsgOc(mf)
    sms = MfUsgSms(mf, options="complex")

    # run with defaults
    mf.write_input()
    success, buff = mf.run_model()
    assert success

    # try different complexity options; all should run successfully
    for complexity in ["simple", "moderate", "complex"]:
        print(f"testing MFUSG with sms complexity: {complexity}")
        sms = MfUsgSms(mf, options=complexity)
        sms.write_file()
        success, buff = mf.run_model()
        assert success, f"{mf.name} did not run"


@requires_exe("mfusg")
def test_usg_load_01B(function_tmpdir, mfusg_01A_nestedgrid_nognc_model_path):
    print("testing 1-layer unstructured mfusg model loading: 01A_nestedgrid_nognc.nam")

    fname = mfusg_01A_nestedgrid_nognc_model_path / "flow.nam"
    assert os.path.isfile(fname), f"nam file not found {fname}"

    # Create the model
    m = MfUsg(
        modelname="usgload_1b",
        verbose=True,
        model_ws=function_tmpdir,
    )

    # Load the model, with checking
    m = m.load(fname, check=True, model_ws=function_tmpdir)

    # assert disu, lpf, bas packages have been loaded
    msg = "flopy failed on loading mfusg disu package"
    assert isinstance(m.disu, MfUsgDisU), msg
    msg = "flopy failed on loading mfusg lpf package"
    assert isinstance(m.lpf, MfUsgLpf), msg
    msg = "flopy failed on loading mfusg bas package"
    assert isinstance(m.bas6, MfUsgBas), msg
    msg = "flopy failed on loading mfusg oc package"
    assert isinstance(m.oc, MfUsgOc), msg
    msg = "flopy failed on loading mfusg sms package"
    assert isinstance(m.sms, MfUsgSms), msg


@requires_exe("mfusg")
def test_usg_load_45usg(function_tmpdir, example_data_path):
    print("testing 3-layer unstructured mfusg model loading: 45usg.nam")

    pthusgtest = example_data_path / "mfusg_test" / "45usg"
    fname = os.path.abspath(os.path.join(pthusgtest, "45usg.nam"))
    assert os.path.isfile(fname), f"nam file not found {fname}"

    # Create the model
    m = MfUsg(modelname="45usg", verbose=True, model_ws=function_tmpdir)

    # Load the model, with checking.
    m = m.load(fname, check=True, model_ws=function_tmpdir)

    # assert disu, lpf, bas packages have been loaded
    msg = "flopy failed on loading mfusg disu package"
    assert isinstance(m.disu, MfUsgDisU), msg
    msg = "flopy failed on loading mfusg lpf package"
    assert isinstance(m.lpf, MfUsgLpf), msg
    msg = "flopy failed on loading mfusg bas package"
    assert isinstance(m.bas6, MfUsgBas), msg
    msg = "flopy failed on loading mfusg oc package"
    assert isinstance(m.oc, MfUsgOc), msg
    msg = "flopy failed on loading mfusg sms package"
    assert isinstance(m.sms, MfUsgSms), msg
    msg = "flopy failed on loading mfusg drn package"
    assert isinstance(m.drn, ModflowDrn), msg
    msg = "flopy failed on loading mfusg wel package"
    assert isinstance(m.wel, MfUsgWel), msg


@requires_exe("mfusg")
def test_usg_rch_evt_models01(function_tmpdir, mfusg_rch_evt_model_path):
    # this test has RCH nrchop == 1, and EVT nevtop == 1
    print(
        "testing unstructured mfusg RCH nrchop == 1, and "
        "EVT nevtop == 1: usg_rch_evt.nam"
    )

    nam = "usg_rch_evt.nam"
    m = MfUsg.load(nam, model_ws=mfusg_rch_evt_model_path, exe_name="mfusg")
    m.riv.check()

    m.model_ws = function_tmpdir
    m.write_input()
    success, buff = m.run_model()
    assert success


@requires_exe("mfusg")
def test_usg_rch_evt_models02(function_tmpdir, mfusg_rch_evt_model_path):
    # this test has RCH nrchop == 2, and EVT nevtop == 2
    print(
        "testing unstructured mfusg RCH nrchop == 2, "
        "and EVT nevtop == 2: usg_rch_evt_nrchop2.nam"
    )

    nam = "usg_rch_evt_nrchop2.nam"
    m = MfUsg.load(nam, model_ws=mfusg_rch_evt_model_path, exe_name="mfusg")

    m.model_ws = function_tmpdir
    m.write_input()
    success, buff = m.run_model()
    assert success


@requires_exe("mfusg")
def test_usg_rch_evt_models02a(function_tmpdir, mfusg_rch_evt_model_path):
    # this test has RCH nrchop == 2, and EVT nevtop == 2
    print(
        "testing unstructured mfusg RCH nrchop == 2, "
        "and EVT nevtop == 2, but with fewer irch nodes: "
        "than in nodelay[0] usg_rch_evt_nrchop2.nam"
    )

    nam = "usg_rch_evt_nrchop2a.nam"
    m = MfUsg.load(nam, model_ws=mfusg_rch_evt_model_path, exe_name="mfusg")

    m.model_ws = function_tmpdir
    m.write_input()
    success, buff = m.run_model()
    assert success


@requires_exe("mfusg")
def test_usg_ss_to_tr(function_tmpdir, mfusg_01A_nestedgrid_nognc_model_path):
    # Test switching steady model to transient
    # https://github.com/modflowpy/flopy/issues/1187

    nam = "flow.nam"
    m = MfUsg.load(
        nam,
        model_ws=mfusg_01A_nestedgrid_nognc_model_path,
        exe_name="mfusg",
    )

    m.model_ws = function_tmpdir
    m.disu.steady = [False]
    m.write_input()
    success, buff = m.run_model()
    assert success

    m = MfUsg.load(nam, model_ws=function_tmpdir, exe_name="mfusg")
    success, buff = m.run_model()
    assert success


@requires_exe("mfusg")
def test_usg_str(function_tmpdir, mfusg_rch_evt_model_path):
    # test mfusg model with str package
    print("testing unstructured mfusg with STR: usg_rch_evt_str.nam")

    nam = "usg_rch_evt_str.nam"
    m = MfUsg.load(nam, model_ws=mfusg_rch_evt_model_path, exe_name="mfusg")

    m.model_ws = function_tmpdir
    m.write_input()
    success, buff = m.run_model()
    assert success


@requires_exe("mfusg")
def test_usg_lak(function_tmpdir, mfusg_rch_evt_model_path):
    # test mfusg model with lak package
    print("testing unstructured mfusg with LAK: usg_rch_evt_lak.nam")

    nam = "usg_rch_evt_lak.nam"
    m = MfUsg.load(nam, model_ws=mfusg_rch_evt_model_path, exe_name="mfusg")

    m.model_ws = function_tmpdir
    m.write_input()
    success, buff = m.run_model()
    assert success


@requires_exe("mfusg")
def test_usg_hfb(function_tmpdir, mfusg_rch_evt_model_path):
    # test mfusg model with hfb package
    print("testing unstructured mfusg with HFB6: usg_rch_evt_hfb.nam")

    nam = "usg_rch_evt_hfb.nam"
    m = MfUsg.load(nam, model_ws=mfusg_rch_evt_model_path, exe_name="mfusg")

    m.model_ws = function_tmpdir
    m.write_input()
    success, buff = m.run_model()
    assert success


# occasional forrtl: error (72): floating overflow
@flaky
@requires_exe("mfusg")
@pytest.mark.slow
def test_freyburg_usg(function_tmpdir, freyberg_usg_model_path):
    # test mfusg model with rch nrchop 3 / freyburg.usg
    print("testing usg nrchop 3: freyburg.usg.nam")

    nam = "freyberg.usg.nam"
    m = MfUsg.load(nam, model_ws=freyberg_usg_model_path, exe_name="mfusg")

    m.model_ws = function_tmpdir
    m.write_input()
    success, buff = m.run_model()
    assert success


# occasional forrtl: error (72): floating overflow
@flaky
@requires_exe("mfusg")
@pytest.mark.slow
def test_freyburg_usg_external(function_tmpdir, freyberg_usg_model_path):
    # test mfusg model after setting all files to external form
    print("testing usg external files: freyburg.usg.nam")

    nam = "freyberg.usg.nam"
    m = MfUsg.load(nam, model_ws=freyberg_usg_model_path, exe_name="mfusg")
    # convert to all open/close
    ext_model_ws = function_tmpdir
    m.external_path = "."
    # reduce nper to speed this test up a bit
    m.disu.nper = 3
    # change dir and write
    m.change_model_ws(ext_model_ws, reset_external=True)
    m.write_input()
    success, buff = m.run_model()
    assert success


def test_usg_modelgrid_without_vertices(freyberg_usg_model_path):
    # the DISU file has no cell vertices, so the loaded model grid has none
    m = MfUsg.load("freyberg.usg.nam", model_ws=freyberg_usg_model_path, check=False)
    with pytest.raises(TypeError, match="UnstructuredGrid has no cell vertices"):
        m.disu.plot()
    plt.close("all")


@requires_exe("mfusg")
def test_flat_array_to_util3d_usg(function_tmpdir, freyberg_usg_model_path):
    # test mfusg model package constructor with flat arrays
    # for layer-based properties
    print("testing usg flat arrays to layer property constructor")

    nam = "freyberg.usg.nam"
    m = MfUsg.load(nam, model_ws=freyberg_usg_model_path, exe_name="mfusg")

    custom_array = m.lpf.hk.array

    msg = "lpf.hk.array should return a flat array disu.nodes long"
    assert custom_array.ndim == 1 and custom_array.size == m.disu.nodes, msg

    # modify hk array and check updates values are in the lpf
    custom_array[m.disu.nodelay[1] : m.disu.nodelay[1] + 2] = 999.9
    lpf_new = MfUsgLpf(m, hk=custom_array)

    msg = "modified flat array provided to lpf constructor is not updated as expected."
    assert (lpf_new.hk[1][:2] == 999.9).all(), msg

    # ensure we can still write the lpf file
    m.model_ws = function_tmpdir
    m.write_input()


@requires_exe("mfusg")
@pytest.mark.slow
@pytest.mark.parametrize(
    "fpth",
    [str(p) for p in (get_example_data_path() / "mfusg_test").rglob("*.nam")],
)
def test_load_usg(function_tmpdir, fpth):
    namfile = Path(fpth)

    m = MfUsg.load(
        namfile,
        model_ws=namfile.parent,
        verbose=True,
        check=False,
    )
    assert m, f"Could not load namefile {namfile}"
    assert m.load_fail is False

    m.change_model_ws(function_tmpdir)
    m.write_input()


def test_free_format_npl(function_tmpdir, freyberg_usg_model_path):
    """Test that free_format_npl controls values per line in array output."""
    nam = "freyberg.usg.nam"

    # Load model with free_format_npl=10
    m = MfUsg.load(nam, model_ws=freyberg_usg_model_path)
    m.free_format_npl = 10
    m.model_ws = function_tmpdir
    m.write_input()

    # Read the written RCH file and check values per line
    rch_file = function_tmpdir / f"{m.name}.rch"
    assert rch_file.is_file()

    with open(rch_file) as f:
        lines = f.readlines()

    # Find a data line (not a header/control record) with multiple values
    for line in lines:
        parts = line.strip().split()
        if len(parts) >= 5:
            try:
                [float(p) for p in parts]
                # This is a data line — verify it has at most 10 values
                assert len(parts) <= 10, (
                    f"Expected at most 10 values per line, got {len(parts)}"
                )
                break
            except ValueError:
                continue

    # Also verify default behavior (npl=None) writes all values on one line
    m2 = MfUsg.load(nam, model_ws=freyberg_usg_model_path)
    assert m2.free_format_npl is None
    out2 = function_tmpdir / "default"
    out2.mkdir()
    m2.model_ws = out2
    m2.write_input()

    rch_file2 = out2 / f"{m2.name}.rch"
    with open(rch_file2) as f:
        lines2 = f.readlines()

    # Find a data line — with default npl it should have more than 10 values
    for line in lines2:
        parts = line.strip().split()
        if len(parts) >= 5:
            try:
                [float(p) for p in parts]
                assert len(parts) > 10, (
                    f"Expected more than 10 values per line with default npl, "
                    f"got {len(parts)}"
                )
                break
            except ValueError:
                continue


def test_free_format_npl_constructor():
    """Test that free_format_npl can be set via constructor kwarg."""
    m = MfUsg(free_format_npl=10)
    assert m.free_format_npl == 10

    m2 = MfUsg()
    assert m2.free_format_npl is None


def small_usg_grid(**kwargs):
    # 2 x 2 cells of size 1, with elevations that differ from the DISU ones
    vertices = [[i, float(i % 3), float(i // 3)] for i in range(9)]
    iverts = [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]]
    return UnstructuredGrid(
        vertices,
        iverts,
        np.array([0.5, 1.5, 0.5, 1.5]),
        np.array([0.5, 0.5, 1.5, 1.5]),
        ncpl=[4],
        top=np.full(4, 100.0),
        botm=np.full(4, -100.0),
        **kwargs,
    )


def add_small_disu(m):
    return MfUsgDisU(
        m,
        nodes=4,
        nlay=1,
        njag=12,
        iac=np.array([3, 3, 3, 3]),
        ja=np.array([0, 1, 2, 1, 0, 3, 2, 0, 3, 3, 1, 2]),
        ivc=0,
        cl12=0.5,
        fahl=1.0,
        area=1.0,
        top=np.array([10.0, 11.0, 12.0, 13.0]),
        bot=np.array([0.0, 1.0, 2.0, 3.0]),
    )


def test_usg_modelgrid_assign_uses_disu_elevations(freyberg_usg_model_path):
    m = MfUsg.load("freyberg.usg.nam", model_ws=freyberg_usg_model_path, check=False)
    gsf = freyberg_usg_model_path / "freyberg.usg.gsf"
    grid = UnstructuredGrid.from_gridspec(gsf)
    m.modelgrid = grid

    mg = m.modelgrid
    assert isinstance(mg, UnstructuredGrid) and mg.is_valid
    np.testing.assert_allclose(mg.top, m.disu.top.array)
    np.testing.assert_allclose(mg.botm, m.disu.bot.array)
    np.testing.assert_array_equal(mg.idomain, m.bas6.ibound.array)
    assert mg.iverts == grid.iverts
    np.testing.assert_allclose(mg.xcellcenters, grid.xcellcenters)
    np.testing.assert_allclose(mg.ycellcenters, grid.ycellcenters)

    # the assigned grid is not modified
    original = UnstructuredGrid.from_gridspec(gsf)
    np.testing.assert_array_equal(grid.top, original.top)
    np.testing.assert_array_equal(grid.botm, original.botm)
    assert grid.idomain is None


def test_usg_modelgrid_update_modelgrid(freyberg_usg_model_path):
    m = MfUsg.load("freyberg.usg.nam", model_ws=freyberg_usg_model_path, check=False)
    grid = UnstructuredGrid.from_gridspec(freyberg_usg_model_path / "freyberg.usg.gsf")
    m.modelgrid = grid
    m.update_modelgrid()

    mg = m.modelgrid
    assert isinstance(mg, UnstructuredGrid) and mg.is_valid
    assert mg.iverts == grid.iverts
    np.testing.assert_allclose(mg.top, m.disu.top.array)
    np.testing.assert_allclose(mg.botm, m.disu.bot.array)


def test_usg_modelgrid_plot_after_update_modelgrid(freyberg_usg_model_path):
    m = MfUsg.load("freyberg.usg.nam", model_ws=freyberg_usg_model_path, check=False)
    grid = UnstructuredGrid.from_gridspec(freyberg_usg_model_path / "freyberg.usg.gsf")
    m.modelgrid = grid
    m.update_modelgrid()

    m.disu.plot()
    PlotMapView(model=m).plot_grid()
    plt.close("all")


def test_usg_modelgrid_assign_before_disu():
    m = MfUsg()
    grid = small_usg_grid()
    m.modelgrid = grid
    add_small_disu(m)

    mg = m.modelgrid
    assert mg.iverts == grid.iverts
    np.testing.assert_allclose(mg.top, [10.0, 11.0, 12.0, 13.0])
    np.testing.assert_allclose(mg.botm, [0.0, 1.0, 2.0, 3.0])


def test_usg_modelgrid_nodes_mismatch():
    vertices = [[i, float(i % 3), float(i // 3)] for i in range(6)]
    iverts = [[0, 1, 4, 3], [1, 2, 5, 4]]
    xc, yc = np.array([0.5, 1.5]), np.array([0.5, 0.5])
    match = "does not match the 4 nodes of the DISU package"

    # grid assigned after the DISU package
    m = MfUsg()
    add_small_disu(m)
    with pytest.raises(ValueError, match=match):
        m.modelgrid = UnstructuredGrid(vertices, iverts, xc, yc, ncpl=[2])

    # grid assigned before the DISU package
    m = MfUsg()
    m.modelgrid = UnstructuredGrid(vertices, iverts, xc, yc, ncpl=[2])
    add_small_disu(m)
    with pytest.raises(ValueError, match=match):
        m.modelgrid


def test_usg_modelgrid_coordinates():
    m = MfUsg()
    add_small_disu(m)
    grid = small_usg_grid(xoff=1000.0, yoff=2000.0, angrot=30.0, crs=26916)
    m.modelgrid = grid

    for update in (False, True):
        if update:
            m.update_modelgrid()
        mg = m.modelgrid
        np.testing.assert_allclose(mg.top, [10.0, 11.0, 12.0, 13.0])
        assert (mg.xoffset, mg.yoffset, mg.angrot) == (1000.0, 2000.0, 30.0)
        assert mg.epsg == grid.epsg == 26916
        np.testing.assert_allclose(mg.xcellcenters, grid.xcellcenters)
        np.testing.assert_allclose(mg.ycellcenters, grid.ycellcenters)
        for xv, xv_expected in zip(mg.xvertices, grid.xvertices):
            np.testing.assert_allclose(xv, xv_expected)
        np.testing.assert_allclose(mg.extent, grid.extent)


def test_usg_modelgrid_without_bas6():
    m = MfUsg()
    add_small_disu(m)
    m.modelgrid = small_usg_grid()

    for _ in range(2):
        mg = m.modelgrid
        assert mg.is_valid and mg.idomain is None
        np.testing.assert_allclose(mg.top, [10.0, 11.0, 12.0, 13.0])
        np.testing.assert_allclose(mg.botm, [0.0, 1.0, 2.0, 3.0])


def test_usg_modelgrid_update_modelgrid_after_load(freyberg_usg_model_path):
    m = MfUsg.load("freyberg.usg.nam", model_ws=freyberg_usg_model_path, check=False)
    m.update_modelgrid()

    mg = m.modelgrid
    assert isinstance(mg, UnstructuredGrid)
    np.testing.assert_allclose(mg.top, m.disu.top.array)
    np.testing.assert_allclose(mg.botm, m.disu.bot.array)
    np.testing.assert_array_equal(mg.idomain, m.bas6.ibound.array)


def test_usg_modelgrid_ja_zero_based():
    m = MfUsg()
    add_small_disu(m)
    iac = np.array([3, 3, 3, 3])
    ja = np.array([0, 1, 2, 1, 0, 3, 2, 0, 3, 3, 1, 2])
    m.modelgrid = small_usg_grid(iac=iac, ja=ja)

    mg = m.modelgrid
    assert (mg.ja.min(), mg.ja.max()) == (0, 3)
    np.testing.assert_array_equal(mg.iac, iac)
    assert (m.disu.ja.array.min(), m.disu.ja.array.max()) == (1, 4)


def add_two_layer_disu(m):
    # two layers of two cells each
    return MfUsgDisU(
        m,
        nodes=4,
        nlay=2,
        njag=12,
        nodelay=[2, 2],
        iac=np.array([3, 3, 3, 3]),
        ja=np.array([0, 1, 2, 1, 0, 3, 2, 3, 0, 3, 2, 1]),
        ivc=0,
        cl12=0.5,
        fahl=1.0,
        area=1.0,
        top=np.array([10.0, 11.0, 5.0, 6.0]),
        bot=np.array([5.0, 6.0, 0.0, 1.0]),
    )


def two_cell_grid(ncells=2):
    vertices = [[i, float(i % 4), float(i // 4)] for i in range(8)]
    iverts = [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6]][:ncells]
    xc = np.array([0.5, 1.5, 2.5])[:ncells]
    yc = np.full(ncells, 0.5)
    return UnstructuredGrid(vertices, iverts, xc, yc, ncpl=[ncells])


def test_usg_modelgrid_cells_per_layer():
    # a grid with the cells of one layer is used for every layer
    m = MfUsg()
    add_two_layer_disu(m)
    m.modelgrid = two_cell_grid()

    mg = m.modelgrid
    assert mg.nnodes == 4
    np.testing.assert_allclose(mg.top, [10.0, 11.0, 5.0, 6.0])
    np.testing.assert_allclose(mg.botm, [5.0, 6.0, 0.0, 1.0])


def test_usg_modelgrid_cells_per_layer_mismatch():
    m = MfUsg()
    add_two_layer_disu(m)
    match = "has 3 cells, which does not match the 4 nodes"
    with pytest.raises(ValueError, match=match):
        m.modelgrid = two_cell_grid(ncells=3)


def test_usg_modelgrid_assign_then_add_dis():
    m = Modflow()
    m.modelgrid = small_usg_grid()
    ModflowDis(m, nlay=1, nrow=3, ncol=5, top=10.0, botm=0.0)

    mg = m.modelgrid
    assert isinstance(mg, StructuredGrid)
    assert (mg.nrow, mg.ncol) == (3, 5)


def test_usg_modelgrid_dis_change_after_assign():
    m = Modflow()
    dis = ModflowDis(m, nlay=1, nrow=3, ncol=5, top=10.0, botm=0.0)
    m.modelgrid = small_usg_grid()
    dis.top = 20.0

    mg = m.modelgrid
    assert isinstance(mg, StructuredGrid)
    np.testing.assert_allclose(mg.top, 20.0)


def test_usg_modelgrid_lenuni():
    m = MfUsg()
    disu = add_small_disu(m)
    disu.lenuni = 1
    m.modelgrid = small_usg_grid()

    assert m.modelgrid.lenuni == disu.lenuni == 1


def test_usg_modelgrid_assign_invalid_grid():
    # a grid without cell vertices is used as assigned
    m = MfUsg()
    add_small_disu(m)
    grid = UnstructuredGrid(
        xcenters=np.array([0.5, 1.5, 0.5, 1.5]),
        ycenters=np.array([0.5, 0.5, 1.5, 1.5]),
        ncpl=[4],
        top=np.full(4, 100.0),
        botm=np.full(4, -100.0),
    )
    assert not grid.is_valid
    m.modelgrid = grid

    assert m.modelgrid is grid


def test_usg_modelgrid_assign_with_dis():
    # with a DIS package, an assigned unstructured grid is used as assigned
    m = Modflow()
    ModflowDis(m, nlay=1, nrow=3, ncol=5, top=10.0, botm=0.0)
    grid = small_usg_grid()
    m.modelgrid = grid

    assert m.modelgrid is grid


def test_usg_modelgrid_update_modelgrid_with_bas6():
    m = MfUsg()
    add_small_disu(m)
    MfUsgBas(m, ibound=1, strt=5.0)
    m.modelgrid = small_usg_grid()
    np.testing.assert_allclose(m.modelgrid.top, [10.0, 11.0, 12.0, 13.0])

    m.disu.top = np.array([20.0, 21.0, 22.0, 23.0])
    m.update_modelgrid()
    np.testing.assert_allclose(m.modelgrid.top, [20.0, 21.0, 22.0, 23.0])

    m.bas6.ibound = np.array([1, 0, 1, 1])
    m.update_modelgrid()
    np.testing.assert_array_equal(np.ravel(m.modelgrid.idomain), [1, 0, 1, 1])


def test_usg_modelgrid_nodes_mismatch_write(function_tmpdir):
    # the grid is checked before the name file is created
    m = MfUsg(modelname="usg", model_ws=function_tmpdir)
    m.modelgrid = two_cell_grid()
    add_small_disu(m)
    with pytest.raises(ValueError, match="does not match the 4 nodes"):
        m.write_input()
    assert not (function_tmpdir / "usg.nam").exists()

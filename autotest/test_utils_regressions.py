"""Regression tests for netcdf, zonbud, check, sfroutputfile, and recarray_utils."""

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from flopy.discretization.modeltime import ModelTime
from flopy.export import netcdf as nc_mod
from flopy.export.netcdf import FILLVALUE, NetCdf
from flopy.utils.check import check, mf6check
from flopy.utils.recarray_utils import create_empty_recarray
from flopy.utils.sfroutputfile import SfrFile
from flopy.utils.zonbud import (
    ZoneBudget,
    _compute_net_budget,
    _get_budget,
    _volumetric_flux,
    _zb_dict_to_recarray,
)

EXAMPLES_DIR = Path(__file__).resolve().parent.parent / "examples" / "data"


class _FakeVar:
    def __init__(self, data, dtype=None, dimensions=("x",)):
        self._data = data
        self.dtype = np.asarray(data).dtype if dtype is None else dtype
        self.dimensions = dimensions

    def __getitem__(self, key):
        return self._data[key]

    def __setitem__(self, key, value):
        if self._data is None:
            self._data = np.array(value, copy=True)
        else:
            self._data[key] = value


class _FakeDataset:
    def __init__(self, variables, dimensions=None, attrs=None):
        self.variables = variables
        self.dimensions = dimensions or {}
        self._attrs = attrs or {}
        self.synced = False

    def ncattrs(self):
        return list(self._attrs.keys())

    def __getitem__(self, key):
        return self._attrs[key]

    def sync(self):
        self.synced = True


class _FakeNetCdf:
    def __init__(self, nc, var_attr_dict, output_filename="base.nc", model=None):
        self.nc = nc
        self.var_attr_dict = var_attr_dict
        self.output_filename = output_filename
        self.model = model
        self.time_values_arg = None
        self.created = {}
        self.logger = SimpleNamespace(warn=lambda msg: None, log=lambda msg: None)

    def log(self, msg):
        pass

    def create_variable(self, name, attrs, dtype, dimensions=None):
        var = _FakeVar(None, dtype=dtype, dimensions=dimensions)
        self.nc.variables[name] = var
        self.created[name] = (var, attrs)
        return var

    def add_global_attributes(self, attrs):
        self.nc._attrs.update(attrs)


def test_netcdf_zeros_like_handles_unmasked_variable():
    src_nc = _FakeDataset(
        variables={
            "plain": _FakeVar(np.array([1.0, 2.0, 3.0])),
            "masked": _FakeVar(
                np.ma.array([1.0, 2.0, 3.0], mask=[False, True, False])
            ),
        },
        dimensions={"x": [0, 1, 2]},
    )
    src = _FakeNetCdf(
        src_nc,
        var_attr_dict={"plain": {}, "masked": {}},
    )
    out = _FakeNetCdf(_FakeDataset({}, dimensions={"x": [0, 1, 2]}), {})
    with patch.object(NetCdf, "empty_like", return_value=out):
        res = NetCdf.zeros_like(src, output_filename="out.nc")

    assert res is out
    assert out.nc.synced
    assert np.array_equal(out.nc.variables["plain"][:], np.array([0.0, 0.0, 0.0]))
    assert np.array_equal(
        out.nc.variables["masked"][:], np.array([0.0, FILLVALUE, 0.0])
    )


def test_netcdf_difference_fixes_import_nan_canceling_and_return():
    fake_nc4 = SimpleNamespace(Dataset=_FakeDataset)
    self_nc = _FakeDataset(
        variables={
            "time": _FakeVar(np.array([1.0])),
            "canceling": _FakeVar(np.array([5.0, -5.0])),
            "with_nan": _FakeVar(np.array([1.0, np.nan, 3.0])),
            "equal": _FakeVar(np.array([2.0, 2.0])),
        },
        dimensions={"x": [0, 1, 2]},
    )
    other_nc = _FakeDataset(
        variables={
            "time": _FakeVar(np.array([1.0])),
            "canceling": _FakeVar(np.array([0.0, 0.0])),
            "with_nan": _FakeVar(np.array([1.0, 0.0, 3.0])),
            "equal": _FakeVar(np.array([2.0, 2.0])),
        },
        dimensions={"x": [0, 1, 2]},
    )
    self_obj = NetCdf.__new__(NetCdf)
    self_obj.nc = self_nc
    self_obj.output_filename = "model.nc"
    self_obj.model = None
    self_obj.var_attr_dict = {"canceling": {}, "with_nan": {}, "equal": {}}
    self_obj.logger = SimpleNamespace(warn=lambda msg: None, log=lambda msg: None)
    self_obj.log = lambda msg: None

    diff_obj = _FakeNetCdf(_FakeDataset({}, dimensions={"x": [0, 1, 2]}), {})
    imported = []

    def _fake_import(name):
        imported.append(name)
        return fake_nc4

    with (
        patch.object(nc_mod, "import_optional_dependency", side_effect=_fake_import),
        patch.object(nc_mod, "NetCdf", return_value=diff_obj),
    ):
        res = NetCdf.difference(self_obj, other_nc, mask_zero_diff=True, onlydiff=True)

    assert imported == ["netCDF4"]
    assert res is diff_obj
    assert diff_obj.nc.synced
    assert "canceling" in diff_obj.created
    assert np.array_equal(diff_obj.created["canceling"][0][:], np.array([5.0, -5.0]))
    assert "with_nan" not in diff_obj.created
    assert "equal" not in diff_obj.created


def test_zb_dict_to_recarray_3_cycle_zone_order():
    ra = _zb_dict_to_recarray(
        {
            "KSTP": [0, 0, 0],
            "KPER": [0, 0, 0],
            "ZONE": [3, 1, 2],
            "FROM_WELLS": [300.0, 100.0, 200.0],
        }
    )
    assert (ra["ZONE_1"][0], ra["ZONE_2"][0], ra["ZONE_3"][0]) == (100.0, 200.0, 300.0)


def test_compute_net_budget_matches_by_name_and_step():
    ra = np.rec.fromrecords(
        [
            (0, 0, "FROM_WELLS", 100.0),
            (0, 0, "FROM_RIVER", 50.0),
            (0, 0, "TO_RIVER", 10.0),
            (0, 0, "TO_WELLS", 5.0),
            (1, 0, "FROM_WELLS", 20.0),
            (1, 0, "TO_WELLS", 3.0),
        ],
        dtype=[
            ("time_step", int),
            ("stress_period", int),
            ("name", object),
            ("ZONE_1", float),
        ],
    )
    nb = _compute_net_budget(ra, {1: "ZONE_1"})
    got = [(int(r["time_step"]), r["name"], float(r["ZONE_1"])) for r in nb]
    assert got == [(0, "WELLS", 95.0), (0, "RIVER", 40.0), (1, "WELLS", 17.0)]


def test_compute_net_budget_handles_unmatched_in_row():
    ra = np.rec.fromrecords(
        [
            (0, 0, "FROM_WELLS", 100.0),
            (0, 0, "FROM_RECHARGE", 25.0),
            (0, 0, "TO_WELLS", 5.0),
        ],
        dtype=[
            ("time_step", int),
            ("stress_period", int),
            ("name", object),
            ("ZONE_1", float),
        ],
    )
    nb = _compute_net_budget(ra, {1: "ZONE_1"})
    got = [(r["name"], float(r["ZONE_1"])) for r in nb]
    assert got == [("WELLS", 95.0), ("RECHARGE", 25.0)]


def test_volumetric_flux_with_skipped_timesteps():
    mt = ModelTime(perlen=[10.0, 20.0], nstp=[2, 2], tsmult=[1.0, 1.0])
    pvt = np.rec.fromrecords(
        [(0.0, 0, 1, 1, 2.0), (0.0, 1, 1, 1, 2.0)],
        dtype=[
            ("totim", float),
            ("kper", int),
            ("kstp", int),
            ("zone", int),
            ("FROM_WELLS", float),
        ],
    )
    vdf = _volumetric_flux(pvt, mt, extrapolate_kper=False)
    assert list(vdf["FROM_WELLS"]) == [10.0, 20.0]
    assert list(vdf["totim"]) == [10.0, 30.0]


def test_accumulate_flow_frf_masks_fzi_tzi_and_f_together():
    class _FakeCBC:
        def get_data(self, text=None, kstpkper=None, totim=None):
            return [np.array([[[-5.0, 0.0, -7.0, 0.0]]])]

    zb = ZoneBudget.__new__(ZoneBudget)
    zb.ncol = 4
    zb.cbc = _FakeCBC()
    zb.izone = np.array([[[1, 0, 1, 2]]])
    zb._zonenamedict = {0: "ZONE_0", 1: "ZONE_1", 2: "ZONE_2"}
    captured = []
    zb._update_budget_fromfaceflow = lambda *a, **k: None
    zb._update_budget_fromssst = lambda fz, tz, f, kstpkper, totim: captured.append(
        (list(fz), list(tz), list(f))
    )
    ich = np.array([[[0, 1, 0, 1]]])
    zb._accumulate_flow_frf("FLOW RIGHT FACE", ich, (0, 0), None)
    assert [c for c in captured if c[2]] == [
        (["FROM_CONSTANT_HEAD"], ["ZONE_2"], [7.0])
    ]


def test_get_budget_does_not_mutate_zones_list():
    ra = np.rec.fromrecords(
        [(0, 0, "FROM_WELLS", 10.0)],
        dtype=[
            ("time_step", int),
            ("stress_period", int),
            ("name", object),
            ("ZONE_1", float),
        ],
    )
    zones = [1]
    res = _get_budget(ra, {1: "ZONE_1"}, zones=zones)
    assert zones == [1]
    assert float(res["ZONE_1"][0]) == 10.0


def test_zonbud_freyberg_fixture():
    loadpth = EXAMPLES_DIR / "zonbud_examples"
    cbc_f = loadpth / "freyberg.gitcbc"
    zon_f = loadpth / "zonef_mlt.zbr"
    zbud_f = loadpth / "freyberg_mlt.csv"
    rows = []
    with open(zbud_f) as f:
        for line in f:
            items = line.split(",")
            if "Time Step" in line:
                kstp, kper, totim = int(items[1]) - 1, int(items[3]) - 1, float(items[5])
            elif "ZONE" in items[1]:
                zonenames = ["_".join(i.strip().split()) for i in items[1:-1]]
            elif "IN" in items[1]:
                flow_dir = "FROM"
            elif "OUT" in items[1]:
                flow_dir = "TO"
            elif (
                "Total" in items[0]
                or "IN-OUT" in items[0]
                or "Percent Error" in items[0]
            ):
                continue
            elif items[0] == "" and items[1] == "\n":
                continue
            else:
                rec = f"{flow_dir}_" + "_".join(items[0].strip().split())
                if rec.startswith(("FROM_", "TO_")):
                    rec = "_".join(rec.split("_")[1:])
                vals = [float(i) for i in items[1:-1]]
                rows.append((totim, kstp, kper, rec) + tuple(vals))
    zba = np.array(
        rows,
        dtype=[
            ("totim", float),
            ("time_step", int),
            ("stress_period", int),
            ("name", "<U50"),
        ]
        + [(z, "<f8") for z in zonenames],
    )
    times = np.unique(zba["totim"])
    zon = ZoneBudget.read_zone_file(zon_f)
    zb = ZoneBudget(cbc_f, zon, totim=times, verbose=False)
    fpa = zb.get_budget()
    for t in times:
        zb_arr = zba[zba["totim"] == t]
        fp_arr = fpa[fpa["totim"] == t]
        for name in fp_arr["name"]:
            r1 = np.asarray(zb_arr["name"] == name).nonzero()
            r2 = np.asarray(fp_arr["name"] == name).nonzero()
            if r1[0].shape[0] < 1 or r2[0].shape[0] < 1:
                continue
            if r1[0].shape[0] != r2[0].shape[0]:
                continue
            a1 = np.array(list(zb_arr[zonenames][r1[0]][0]))
            a2 = np.array(list(fp_arr[zonenames][r2[0]][0]))
            assert np.allclose(a1, a2, 1e-2)


def _make_check(grid_type="structured", pkg_name="WEL", **mg_kwargs):
    defaults = {
        "structured": dict(nlay=2, nrow=3, ncol=4),
        "vertex": dict(nlay=2, ncpl=5),
        "unstructured": dict(nnodes=6),
    }[grid_type]
    defaults.update(mg_kwargs)
    mg = SimpleNamespace(grid_type=grid_type, **defaults)
    model = SimpleNamespace(modelgrid=mg, name="m", structured=grid_type == "structured")
    pkg = SimpleNamespace(parent=model, name=[pkg_name])
    return model, pkg


def test_check_property_thresholds_not_mutated():
    orig = check.property_threshold_values["hk"]
    _, pkg = _make_check()
    c1 = check(pkg, verbose=False, property_threshold_values={"hk": (99, 100)})
    c2 = check(pkg, verbose=False)
    assert c1.property_threshold_values["hk"] == (99, 100)
    assert c2.property_threshold_values["hk"] == orig
    assert check.property_threshold_values["hk"] == orig
    with pytest.warns(DeprecationWarning):
        c3 = mf6check(pkg, verbose=False, property_threshold_values={"hk": (1, 2)})
        c4 = mf6check(pkg, verbose=False)
    assert c3.property_threshold_values["hk"] == (1, 2)
    assert c4.property_threshold_values["hk"] == orig


def test_check_isvalid_rejects_negative_indices():
    _, pkg_s = _make_check("structured")
    cs = check(pkg_s, verbose=False)
    assert not np.any(cs.isvalid((np.array([-1]), np.array([0]), np.array([0]))))
    assert not np.any(cs.isvalid((np.array([0]), np.array([-1]), np.array([0]))))
    assert not np.any(cs.isvalid((np.array([0]), np.array([0]), np.array([-1]))))
    assert np.all(cs.isvalid((np.array([0]), np.array([2]), np.array([3]))))

    _, pkg_v = _make_check("vertex")
    cv = check(pkg_v, verbose=False)
    assert not np.any(cv.isvalid((np.array([-1]), np.array([0]))))
    assert not np.any(cv.isvalid((np.array([0]), np.array([-1]))))
    assert np.all(cv.isvalid((np.array([1]), np.array([4]))))

    _, pkg_u = _make_check("unstructured")
    cu = check(pkg_u, verbose=False)
    assert not np.any(cu.isvalid((np.array([-1]),)))
    assert np.all(cu.isvalid((np.array([5]),)))


def test_check_list_spd_violations_int32_and_package_name():
    _, pkg = _make_check("structured", pkg_name="WEL")
    c = check(pkg, verbose=False)
    spd = np.rec.fromrecords(
        [(0, 1, 2, -1.5)],
        dtype=[("k", np.int32), ("i", np.int32), ("j", np.int32), ("flux", float)],
    )
    sa = c._list_spd_check_violations(
        spd, np.array([True]), col="flux", error_name="bad", error_type="Error"
    )
    assert len(sa) == 1
    assert sa["package"][0] == "WEL"
    assert (sa["k"][0], sa["i"][0], sa["j"][0]) == (0, 1, 2)

    spd2 = np.rec.fromrecords(
        [(0, 1, 2, -1.5), (1, 2, 3, -2.5)],
        dtype=[("k", np.int32), ("i", np.int32), ("j", np.int32), ("flux", float)],
    )
    sa2 = c._list_spd_check_violations(
        spd2, np.array([True, True]), col="flux", error_name="bad", error_type="Error"
    )
    assert len(sa2) == 2
    assert list(sa2["package"]) == ["WEL", "WEL"]

    c.values(np.array([[[1.0, 2.0]]]), np.array([[[True, False]]]), error_name="v")
    assert c.summary_array["package"][0] == "WEL"


def test_check_unstructured_get_cell_inds_returns_tuple():
    _, pkg_u = _make_check("unstructured")
    cu = check(pkg_u, verbose=False)
    spd = np.rec.fromrecords([(2,), (4,)], dtype=[("node", np.int32)])
    inds = cu._get_cell_inds(spd)
    assert isinstance(inds, tuple) and len(inds) == 1
    assert np.array_equal(inds[0], np.array([2, 4], dtype=np.int32))


def test_check_disu_get_neighbors_replaces_pad_with_nan():
    disu = SimpleNamespace(
        _neighboring_nodes=[np.array([2, 3]), np.array([1])],
        iac=SimpleNamespace(array=np.array([3, 2])),
    )
    mg = SimpleNamespace(grid_type="unstructured", nnodes=3)
    model = SimpleNamespace(
        modelgrid=mg,
        name="m",
        structured=False,
        get_package_list=lambda: ["DISU"],
        disu=disu,
    )
    pkg = SimpleNamespace(parent=model, name=["NPF"])
    c = check(pkg, verbose=False)
    arr = np.array([10.0, 20.0, 30.0])
    nb = c.get_neighbors(arr)
    assert nb.shape == (2, 2)
    assert np.isnan(nb[1, 1])
    assert not np.any(nb == -1e9)
    assert np.allclose(nb[:, 0], [20.0, 30.0])
    assert nb[0, 1] == 10.0


def test_mf6check_get_cell_inds_no_buffer_corruption():
    _, pkg = _make_check("structured")
    with pytest.warns(DeprecationWarning):
        c = mf6check(pkg, verbose=False)
    spd = np.rec.fromrecords(
        [((0, 1, 2), -1.0), ((1, 2, 3), -2.0)],
        dtype=[("cellid", object), ("q", float)],
    )
    inds = c._get_cell_inds(spd)
    assert len(inds) == 3
    assert [a.dtype for a in inds] == [np.int32, np.int32, np.int32]
    assert np.array_equal(inds[0], np.array([0, 1], dtype=np.int32))
    assert np.array_equal(inds[1], np.array([1, 2], dtype=np.int32))
    assert np.array_equal(inds[2], np.array([2, 3], dtype=np.int32))


def test_sfr_single_segment_multistep_kstpkper(tmp_path):
    sfrout2 = SfrFile(EXAMPLES_DIR / "sfr_examples" / "sfroutput2.txt")
    df2 = sfrout2.get_dataframe()
    assert list(df2["kstpkper"]) == [(0, 0)] * 3 + [(49, 1)] * 3

    tr = SfrFile(EXAMPLES_DIR / "sfr_examples" / "test1tr.flw")
    dft = tr.get_dataframe()
    assert len(dft) == 1080
    assert dft["kstpkper"].nunique() == 30

    # Single-segment, single-reach, 3 timesteps
    one_reach = tmp_path / "single.flw"
    header = (
        " LAYER ROW COL. STREAM  RCH.  FLOW INTO     FLOW TO   FLOW OUT OF"
        "   OVRLND.     DIRECT     STREAM       STREAM     STREAM     STREAM"
        "   STREAMBED  STREAMBED\n"
        "                SEG.NO.  NO.  STRM. RCH.    AQUIFER    STRM. RCH."
        "    RUNOFF     PRECIP       ET          HEAD       DEPTH      WIDTH"
        "   CONDCTNC.   GRADIENT\n\n"
    )
    row = "   1    1    1     1     1    1.0 0.0 1.0 0.0 0.0 0.0 10.0 1.0 2.0 0.5 0.1\n"
    blocks = []
    for kper, kstp in [(1, 1), (1, 2), (2, 1)]:
        blocks.append(f"\n STREAM LISTING     PERIOD      {kper}   STEP        {kstp}\n\n{header}{row}")
    one_reach.write_text("".join(blocks))
    sfr1 = SfrFile(one_reach)
    df1 = sfr1.get_dataframe()
    assert list(df1["kstpkper"]) == [(0, 0), (1, 0), (0, 1)]


def test_create_empty_recarray_sets_default_for_all_floats():
    dt = np.dtype(
        [("f16", np.float16), ("f32", np.float32), ("f64", np.float64), ("i32", np.int32)]
    )
    r = create_empty_recarray(2, dt, default_value=-999.0)
    assert np.all(r["f16"] == np.float16(-999.0))
    assert np.all(r["f32"] == np.float32(-999.0))
    assert np.all(r["f64"] == -999.0)
    assert np.all(r["i32"] == 0)

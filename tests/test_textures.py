
import pytest
import torch

import gnrx.data.textures as T


def _source(seed=0, n=256):
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(3, n, n, generator=g)
    return T.Source(T.gaussian_blur(base, 1.0))


def test_identity_window_is_a_plain_crop():
    src = _source()
    x = src.window(0, 0, 256)
    y = T.sample_window(src, (31.5 + 64, 31.5 + 32), 64, 1.0)
    assert torch.allclose(y, x[:, 64:128, 32:96], atol=1e-5)


def test_window_outside_the_source_is_refused():
    src = _source()
    with pytest.raises(T.OutsideSource):
        T.sample_window(src, (2.0, 250.0), 64, 2.0, (1.2, 1.2), 0.7)


def test_fit_center_keeps_every_window_inside():
    src = _source(n=768)
    g = torch.Generator().manual_seed(0)
    for i in range(200):
        geo = T.draw_geometry(g, T.GeometryConfig(), 64)
        r = T.window_reach(64, geo["zoom"], geo["stretch"], geo["warp"])
        nominal = (float(torch.rand(()) * 767), float(torch.rand(()) * 767)) if i > 3 else [(0, 0), (0, 767), (767, 0), (767, 767)][i]
        c = T.fit_center(nominal, r, 768, 768)
        y = T.sample_window(src, c, 64, geo["zoom"], geo["stretch"], geo["angle"], geo["warp"])   # raises if outside
        assert y.shape == (3, 64, 64)


def test_values_stay_in_unit_range():
    ctx = T.Context(T.Source(torch.full((3, 256, 256), 0.97)), [], [("Other", _source(2))])
    for i in range(20):
        x, _, _, p = T.make_crop(ctx, (128.0, 128.0), True, 300 + i)
        assert x.min() >= 0 and x.max() <= 1


def _ctx():
    return T.Context(_source(1), [_source(1)], [("Other", _source(2))])


def test_crop_is_deterministic_and_labels_consistent():
    a = T.make_crop(_ctx(), (128.0, 128.0), True, 7)
    b = T.make_crop(_ctx(), (128.0, 128.0), True, 7)
    assert torch.equal(a[0], b[0]) and torch.equal(a[1], b[1])
    x, y, k, p = a
    assert ((k > 0) == (y > 0)).all()
    assert 1 <= len(p["anomalies"]) <= 3
    assert y.float().mean() <= T.AnomalyConfig().max_total_fraction + 1e-9
    for an in p["anomalies"]:
        assert an["kind"] in T.KINDS and 0.9 <= an["opacity"] <= 1.0


def test_empty_crop_has_no_mask():
    x, y, k, p = T.make_crop(_ctx(), (100.0, 60.0), False, 3)
    assert y.sum() == 0 and k.sum() == 0 and p["anomalies"] == []


def test_area_and_kinds_over_many_crops():
    kinds, areas = set(), []
    for i in range(60):
        _, y, k, p = T.make_crop(_ctx(), (128.0, 128.0), True, 100 + i)
        kinds |= {a["kind"] for a in p["anomalies"]}
        areas += [a["area"] for a in p["anomalies"]]
    assert kinds == set(T.AnomalyConfig().kinds)
    assert min(areas) >= 60 and max(areas) <= 0.10 * 64 * 64


def test_no_foreign_without_other_materials():
    ctx = T.Context(_source(1), [_source(1)], [])
    for i in range(30):
        _, _, _, p = T.make_crop(ctx, (128.0, 128.0), True, 200 + i)
        assert all(a["kind"] != "foreign" for a in p["anomalies"])


def test_stable_seed():
    assert T.stable_seed(0, "Asphalt", "Test") == T.stable_seed(0, "Asphalt", "Test")
    assert T.stable_seed(0, "Asphalt", "Test") != T.stable_seed(0, "Asphalt", "Train")

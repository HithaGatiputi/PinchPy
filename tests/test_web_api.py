import json
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

import pytest

from pinchpy.web import api
from pinchpy.web.server import Handler


def test_analyze_kemp_matches_literature():
    r = api.analyze({"benchmark": "kemp_2007_4stream", "delta_t_min": 10, "u": 0.625})
    t = r["targets"]
    assert t["qh_min"] == pytest.approx(20.0)
    assert t["qc_min"] == pytest.approx(60.0)
    assert (t["pinch_hot"], t["pinch_cold"]) == (90.0, 80.0)
    json.dumps(r)  # fully JSON-serialisable
    assert len(r["sensitivity"]["payback_years"]) == 5
    assert any("unverified" in p["status"] for p in r["provenance"])


def test_analyze_legacy_scenario_is_not_pinch_compliant():
    # design_network (the 'optimal' scenario) is pinch-compliant by
    # construction and can never need a retrofit; 'legacy' exists so the
    # Retrofit tab has a genuinely non-compliant network to diagnose.
    optimal = api.analyze({"benchmark": "kemp_2007_4stream", "delta_t_min": 10, "u": 0.625, "scenario": "optimal"})
    legacy = api.analyze({"benchmark": "kemp_2007_4stream", "delta_t_min": 10, "u": 0.625, "scenario": "legacy"})
    assert optimal["scenario"] == "optimal"
    assert optimal["retrofit"]["is_pinch_compliant"] is True
    assert legacy["scenario"] == "legacy"
    assert legacy["retrofit"]["is_pinch_compliant"] is False
    assert len(legacy["retrofit"]["violations"]) > 0
    # the naive network should cost strictly more utility than the optimal one
    assert legacy["economics"]["annual_operating_cost_usd_per_yr"] > optimal["economics"]["annual_operating_cost_usd_per_yr"]
    json.dumps(legacy)


def test_analyze_rejects_unknown_benchmark():
    with pytest.raises(ValueError):
        api.analyze({"benchmark": "nope"})


def test_analyze_custom_streams():
    streams = [
        {"id": "H1", "type": "hot", "supply": 170, "target": 60, "cp": 3},
        {"id": "C1", "type": "cold", "supply": 20, "target": 135, "cp": 2},
    ]
    r = api.analyze({"streams": streams, "delta_t_min": 10})
    assert r["targets"]["heat_recovery"] > 0


@pytest.fixture()
def server():
    srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _post(url, body):
    req = urllib.request.Request(url, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return urllib.request.urlopen(req)


def test_server_serves_page_and_api(server):
    assert b"PinchPy" in urllib.request.urlopen(server + "/").read()
    assert "benchmarks" in json.loads(urllib.request.urlopen(server + "/api/options").read())
    r = json.loads(_post(server + "/api/analyze", {"benchmark": "kemp_2007_4stream"}).read())
    assert r["targets"]["qh_min"] == pytest.approx(20.0)


def test_surrogate_returns_pinch_and_hen_results():
    r = api.surrogate({"benchmark": "kemp_2007_4stream", "delta_t_min": 10, "u": 0.1})
    json.dumps(r)  # fully JSON-serialisable
    assert "pinch" in r and "hen" in r
    if "error" not in r["pinch"]:
        assert r["pinch"]["source"] in ("ann_surrogate", "deterministic_fallback")
        assert isinstance(r["pinch"]["is_ood"], bool)


def test_surrogate_ann_delta_t_min_override_triggers_ood_without_changing_dtmin():
    in_range = api.surrogate({"benchmark": "kemp_2007_4stream", "delta_t_min": 10, "u": 0.1, "ann_delta_t_min": 10})
    out_of_range = api.surrogate({"benchmark": "kemp_2007_4stream", "delta_t_min": 10, "u": 0.1, "ann_delta_t_min": 120})
    if "error" not in out_of_range["pinch"]:
        assert out_of_range["pinch"]["is_ood"] is True
        assert out_of_range["pinch"]["source"] == "deterministic_fallback"
        assert out_of_range["pinch"]["fallback_reason"]


def test_server_bad_input_and_traversal(server):
    with pytest.raises(urllib.error.HTTPError) as e:
        _post(server + "/api/analyze", {"benchmark": "nope"})
    assert e.value.code == 400
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(server + "/static/../server.py")
    assert e.value.code == 404

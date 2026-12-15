"""全部の主張を全部の実装で再算し、主張とも実装どうしとも一致するか見る。"""
import pytest

from saisan.core import (all_claims, all_impls, check_against_claim,
                         check_between_impls, load_impl)

CLAIMS = all_claims()
IMPLS = all_impls()
IDS = [c["id"] for c in CLAIMS]


@pytest.fixture(scope="session")
def results():
    out = {}
    for claim in CLAIMS:
        mods = {name: load_impl(name) for name in IMPLS}
        out[claim["id"]] = {n: m.solve(dict(claim["problem"])) for n, m in mods.items()}
    return out


@pytest.mark.parametrize("claim", CLAIMS, ids=IDS)
def test_matches_claim(claim, results):
    bad = []
    for name, res in results[claim["id"]].items():
        bad += [f"[{name}] {line}" for line in check_against_claim(claim, res)]
    assert not bad, "主張と食いちがう:\n" + "\n".join(bad)


@pytest.mark.parametrize("claim", CLAIMS, ids=IDS)
def test_impls_agree(claim, results):
    bad = check_between_impls(results[claim["id"]])
    assert not bad, "実装どうしが食いちがう:\n" + "\n".join(bad)


def test_has_two_impls():
    assert len(IMPLS) >= 2, "突き合わせには実装が 2 つ以上いる"

"""Unit tests: run with  `python -m pytest tests -q`  (or `python tests/test_optimizers.py`)."""
import copy, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import torch
from coba import CoBA, ACoBA, gamma_paper, gamma_classical, inner_products, RULES


def _model():
    torch.manual_seed(0)
    return torch.nn.Sequential(torch.nn.Linear(5, 8), torch.nn.Tanh(), torch.nn.Linear(8, 3)).double()


def _run(opt_fn, steps=30, zero="opt"):
    m = _model()
    opt = opt_fn(m.parameters())
    torch.manual_seed(1)
    X, Y = torch.randn(64, 5).double(), torch.randint(0, 3, (64,))
    for s in range(steps):
        idx = torch.randint(0, 64, (16,))
        opt.zero_grad()
        torch.nn.functional.cross_entropy(m(X[idx]), Y[idx]).backward()
        opt.step()
    return torch.cat([p.detach().reshape(-1) for p in m.parameters()]), opt


def test_coba_M0_equals_amsgrad():
    a, _ = _run(lambda p: torch.optim.Adam(p, lr=1e-2, amsgrad=True))
    b, _ = _run(lambda p: CoBA(p, lr=1e-2, M=0.0))
    assert torch.allclose(a, b, atol=1e-12), (a - b).abs().max()


def test_coba_sync_free_equals_reference():
    for r in RULES:
        a, _ = _run(lambda p: CoBA(p, lr=1e-2, cg_rule=r, M=1e-1, a=0.5))
        b, _ = _run(lambda p: CoBA(p, lr=1e-2, cg_rule=r, M=1e-1, a=0.5, sync_free=True))
        assert torch.allclose(a, b, atol=1e-10, rtol=0), (r, (a - b).abs().max())


def test_acoba_reduces_to_amsgrad():
    a, _ = _run(lambda p: torch.optim.Adam(p, lr=1e-2, amsgrad=True))
    for flat in (True, False):
        b, _ = _run(lambda p: ACoBA(p, lr=1e-2, M=0.0, adapt_lr=False, second_moment="g", flat=flat))
        assert torch.allclose(a, b, atol=1e-12), (flat, (a - b).abs().max())


def test_acoba_flat_equals_nonflat():
    a, _ = _run(lambda p: ACoBA(p, lr=1e-2, cg_rule="HZ", flat=True))
    b, _ = _run(lambda p: ACoBA(p, lr=1e-2, cg_rule="HZ", flat=False))
    assert torch.allclose(a, b, atol=1e-12)


def test_acoba_survives_model_zero_grad():
    # user calls model.zero_grad() (sets grads to None) -> optimizer must repair itself
    m = _model(); opt = ACoBA(m.parameters(), lr=1e-2)
    X, Y = torch.randn(16, 5).double(), torch.randint(0, 3, (16,))
    for _ in range(3):
        m.zero_grad()
        torch.nn.functional.cross_entropy(m(X), Y).backward()
        opt.step()
    assert all(torch.isfinite(p).all() for p in m.parameters())


def test_gamma_bounded_and_sign():
    _, opt = _run(lambda p: ACoBA(p, lr=1e-2, cg_rule="HS", gamma_max=1.0))
    g = opt.diagnostics()["gamma"]
    assert 0.0 <= g <= 1.0


def test_classical_vs_paper_sign():
    torch.manual_seed(0)
    g, gp, d = torch.randn(10).double(), torch.randn(10).double(), torch.randn(10).double()
    ip = inner_products(g, gp, d)
    for r in ("HS", "DY", "HZ"):        # formulas containing d flip sign
        assert torch.allclose(gamma_paper(r, **ip), -gamma_classical(r, **ip))
    for r in ("FR", "PRP"):             # formulas without d do not
        assert torch.allclose(gamma_paper(r, **ip), gamma_classical(r, **ip))


def test_all_rules_run():
    for r in RULES:
        for cls in (CoBA, ACoBA):
            x, _ = _run(lambda p: cls(p, lr=1e-2, cg_rule=r), steps=10)
            assert torch.isfinite(x).all()


def test_fast_acoba_matches_reference_implementation():
    # the in-place implementation must reproduce the straightforward one (used for the paper's runs)
    sys.path.insert(0, os.path.dirname(__file__))
    from acoba_ref import ACoBARef
    for rule in RULES:
        for kw in ({}, dict(smooth_gamma=False), dict(adapt_lr=False, second_moment="g"), dict(weight_decay=1e-3)):
            a, _ = _run(lambda p: ACoBA(p, lr=1e-2, cg_rule=rule, **kw), steps=40)
            b, _ = _run(lambda p: ACoBARef(p, lr=1e-2, cg_rule=rule, **kw), steps=40)
            assert torch.allclose(a, b, atol=1e-10, rtol=0), (rule, kw, (a - b).abs().max())


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("PASS", k)

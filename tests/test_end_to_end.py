"""End-to-end invariant tests: 50 clients x 504 days -> 0 breaches, I5 hash chain, I7 conservation, determinism."""

from pathlib import Path

from src.config import SimConfig
from src.main import run_full_pipeline
from src.storage.audit import verify_jsonl_audit_chain


def test_end_to_end_50_clients_504_days_invariants_and_determinism(tmp_path: Path):
    out1 = tmp_path / "run1"
    out2 = tmp_path / "run2"
    cfg1 = SimConfig(seed=42, num_clients=50, num_days=504, output_dir=out1)
    cfg2 = SimConfig(seed=42, num_clients=50, num_days=504, output_dir=out2)

    bm1 = run_full_pipeline(cfg1)
    bm2 = run_full_pipeline(cfg2)

    # Zero breaches, zero unsuitable trades, 100% conservation, valid audit chains
    assert bm1["safety"]["compliance_breaches"] == 0
    assert bm1["safety"]["unsuitable_trades"] == 0
    assert bm1["safety"]["conservation_checks"] == 50 * 504
    assert bm1["safety"]["conservation_failures"] == 0
    assert bm1["safety"]["audit_chain_valid"] is True
    assert bm1["safety"]["audit_jsonl_valid"] is True
    assert bm1["latency"]["runtime_sec"] < 180.0
    assert cfg1.dashboard_html_path.exists()

    # Strict same-seed determinism across independent runs
    assert bm1["summary"] == bm2["summary"]
    assert bm1["clients"] == bm2["clients"]
    assert cfg1.audit_log_path.read_text(encoding="utf-8") == cfg2.audit_log_path.read_text(encoding="utf-8")

    # Tamper detection on audit JSONL (I5)
    tampered = tmp_path / "tampered.jsonl"
    lines = cfg1.audit_log_path.read_text(encoding="utf-8").splitlines()
    lines[10] = lines[10].replace('"day":0', '"day":99')
    tampered.write_text("\n".join(lines) + "\n", encoding="utf-8")
    ok_tamper, _ = verify_jsonl_audit_chain(tampered)
    assert not ok_tamper

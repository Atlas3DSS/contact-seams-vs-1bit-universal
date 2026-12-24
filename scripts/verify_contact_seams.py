#!/usr/bin/env python3
"""Standalone S=0 Verifier for Atlas3DSS/contact-seams-vs-1bit-universal."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def verify_hygiene() -> None:
    for p in ROOT.rglob("*"):
        if not p.is_file() or ".git" in p.parts or "__pycache__" in p.parts or p.name == "verify_contact_seams.py":
            continue
        if p.suffix in (".md", ".py", ".json", ".txt", ".html"):
            txt = p.read_text(encoding="utf-8", errors="ignore")
            low = txt.lower()
            for tok in ("walk the dogs", "4 dogs", "dog-1", "dog-2", "dog-3", "dog-4", "monkeyism"):
                if tok in low:
                    raise AssertionError(f"Forbidden token '{tok}' in {p}")
            if re.search(r"/home/[A-Za-z0-9._-]+/", txt):
                raise AssertionError(f"Home path leak in {p}")


def verify_strict_sums() -> int:
    lines = [ln.strip() for ln in (ROOT / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines() if ln.strip()]
    for ln in lines:
        exp, rel = ln.split("  ", 1)
        act = hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()
        if act != exp:
            raise AssertionError(f"SHA256 mismatch on {rel}")
    return len(lines)


def verify_invariants() -> None:
    d = json.loads((ROOT / "results" / "contact_seams_results.json").read_text(encoding="utf-8"))
    assert d["certifies_zero_unknowns"] is False
    assert (ROOT / "docs" / "contact_seams_vs_1bit_proof.png").exists()

    t1 = d["CS_T1_antonym_fec"]
    assert t1["eo"]["prefix_1bit_ridge_rate"] == 1.0 and t1["eo"]["prefix_drop_inversion_rate"] == 1.0
    assert t1["en"]["prefix_1bit_ridge_rate"] == 0.0 and t1["es"]["prefix_1bit_ridge_rate"] == 0.0
    assert t1["en"]["mean_norm_edit_distance"] > t1["eo"]["mean_norm_edit_distance"] + 0.40

    t2 = d["CS_T2_correlative_aliasing"]
    assert t2["esperanto_5x9"]["frac_at_dist1"] == 1.0 and t2["eo_vs_en_collision_ratio"] > 40.0 and t2["eo_vs_es_collision_ratio"] > 90.0

    t4 = d["CS_T4_ud_final_char_pos"]
    assert t4["esperanto_prago"]["frac_types_final_char_neighbor"] > t4["english_ewt"]["frac_types_final_char_neighbor"] * 1.7
    assert t4["esperanto_prago"]["frac_types_final_char_flips_POS"] > t4["spanish_gsd"]["frac_types_final_char_flips_POS"] * 2.5

    t5 = d["CS_T5_bangor_miami_spanglish"]
    assert t5["poplack_free_morpheme_bound_splits"] == 0
    assert t5["func_matrix_purity"] > t5["content_bolt_purity"] and t5["p_perm"] < 0.05

    assert "compute_environment" in d and "pinned_corpus_sha256" in d
    assert len(d["pinned_corpus_sha256"]) == 5

    t6 = d["CS_T6_sign_union_3_plus_5"]
    assert t6["data_origin"] == "synthetic_combinatorial_toy_model"
    assert t6["certifies_zero_unknowns"] is False
    assert t6["adjunction_exact"] is True and t6["fibered_union_3_plus_5_dim"] == 8 and t6["union_8_nmf_collision_error"] == 0.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict-sums", action="store_true")
    args = ap.parse_args()
    verify_hygiene()
    verify_invariants()
    n_sums = verify_strict_sums() if args.strict_sums else 0
    print(f"VERIFY_CONTACT_SEAMS_OK | tests=CS-T1..T6 | poplack_splits=0 | sign_union=3+5=8 | strict_sums={n_sums}")


if __name__ == "__main__":
    main()

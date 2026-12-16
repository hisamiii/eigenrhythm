#!/usr/bin/env bash
# Fast (<30s CPU) pre-commit lint + ML invariant & adversarial mutant gate.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

resolve_venv() {
    if [[ -n "${EIGENRHYTHM_VENV:-}" && -x "${EIGENRHYTHM_VENV}/bin/python" ]]; then
        printf '%s\n' "$EIGENRHYTHM_VENV"
        return 0
    fi
    if [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
        printf '%s\n' "$REPO_ROOT/.venv"
        return 0
    fi
    local git_common_dir
    if git_common_dir="$(git -C "$REPO_ROOT" rev-parse --path-format=absolute --git-common-dir 2>/dev/null)"; then
        local common_root
        common_root="$(dirname "$git_common_dir")"
        if [[ -x "$common_root/.venv/bin/python" ]]; then
            printf '%s\n' "$common_root/.venv"
            return 0
        fi
    fi
    if [[ -x "/home/q/Development/Projects/music-discovery/.venv/bin/python" ]]; then
        printf '%s\n' "/home/q/Development/Projects/music-discovery/.venv"
        return 0
    fi
    echo "ERROR: could not locate .venv with python/ruff/pytest (set EIGENRHYTHM_VENV)" >&2
    return 1
}

VENV="$(resolve_venv)"
RUFF="$VENV/bin/ruff"
PYTHON="$VENV/bin/python"

if [[ ! -x "$RUFF" ]]; then
    echo "ERROR: ruff not found at $RUFF" >&2
    exit 1
fi

START_NS="$(date +%s%N)"

echo "[invariant-gate] ruff check --select F,E9 src tests scripts"
"$RUFF" check --select F,E9 src tests scripts

echo "[invariant-gate] pytest fast CPU mutant & invariant suite"
PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" -m pytest -q \
    tests/test_audit4_eval_harvest_fixes.py::test_nan_inf_fail_closed_ranking_metrics \
    tests/test_audit4_eval_harvest_fixes.py::test_gate1_corrupt_held_supports_2d_item_masked_sparse_and_torch \
    tests/test_audit4_eval_harvest_fixes.py::test_gate2_catches_depth_inflation_masked_by_user_offsets \
    tests/test_audit4_eval_harvest_fixes.py::test_gate3_and_gate4_fail_closed_on_nan_inf \
    tests/test_audit4_eval_harvest_fixes.py::test_academic_suite_load_p6_catalog_ro_canonicalizes_and_accepts_override \
    tests/test_audit4_eval_harvest_fixes.py::test_harvest_previews_kana_v_digraphs_and_resolvers_guards \
    tests/test_eval_harness.py \
    tests/test_taste_xfmr_p3.py::test_null_sanity_val_metrics_prevent_collapsed_or_nan_inflation \
    tests/test_taste_xfmr_p3.py::test_dpo_loss_finite_grads_kl_anchor_parity_and_novelty_monotonicity \
    tests/test_taste_xfmr_p3.py::test_dpo_module_train_keeps_ref_model_permanently_in_eval \
    tests/test_taste_xfmr_audit_fixes.py::test_dpo_uses_reverse_kl_not_forward_kl \
    tests/test_w4_teacher_prep_fixes.py::test_finding3_and_9_kana_dakuten_unified_and_bare_with_text01 \
    tests/test_w4_teacher_prep_fixes.py::test_finding4_shift_and_trim_invariant_fingerprint_mutant \
    tests/test_w4_teacher_prep_fixes.py::test_b610_finding2_extract_clean_p6_artist_csr_mega_user_and_live_probe \
    tests/test_w4_teacher_prep_fixes.py::test_b610_finding3_canonical_artist_id_override_parity \
    tests/test_phase6e_unified.py::test_external_lb_cf_strict_zero_leakage_exclusions \
    tests/test_phase6g.py::test_adaptive_eb_shrinkage_monotone_and_backward_compat \
    tests/test_wave3_data_hygiene.py::test_dsp_clean_music_passes_and_fingerprint_is_gain_invariant \
    tests/test_audit5_fixes.py

END_NS="$(date +%s%N)"
ELAPSED_MS=$(( (END_NS - START_NS) / 1000000 ))
ELAPSED_S="$(awk "BEGIN { printf \"%.2f\", $ELAPSED_MS / 1000 }")"
echo "[invariant-gate] PASS in ${ELAPSED_S}s"

"""
Layer 4 unit tests — no models or GPU needed.

Run:
    pytest tests/test_fusion.py -v
"""
import pytest
import numpy as np
from src.common.config import FusionConfig
from src.common.schemas import Layer3Features, FusionResult
from src.fusion_scoring.fusion import Layer2Scores, compute_risk, batch_compute_risk
from src.fusion_scoring.router import route, summarise_actions


# ── Fixtures ──────────────────────────────────────────────────────────────

def make_l2(p_lr=0.0, p_rf=0.0, p_bilstm=0.0, p_simcse=0.0):
    return Layer2Scores(p_lr=p_lr, p_rf=p_rf,
                        p_bilstm=p_bilstm, p_simcse=p_simcse)

def make_l3(trust=1.0, drift_max=0.0, drift_flag=0,
            register_score=0.0, register_flag=0):
    return Layer3Features(
        trust_score=trust, drift_mean=drift_max/2,
        drift_max=drift_max, drift_flag=drift_flag,
        register_score=register_score, register_flag=register_flag,
    )

DEFAULT_CFG = FusionConfig()


# ── Formula correctness ───────────────────────────────────────────────────

class TestFusionFormula:
    def test_all_zero_signals_gives_zero_risk(self):
        result = compute_risk(make_l2(), make_l3(), DEFAULT_CFG)
        assert result.risk_score == 0.0
        assert result.action == "pass"

    def test_all_max_signals_gives_high_risk(self):
        l2 = make_l2(1.0, 1.0, 1.0, 1.0)
        l3 = make_l3(trust=0.0, drift_max=1.0, drift_flag=1,
                     register_score=1.0, register_flag=1)
        result = compute_risk(l2, l3, DEFAULT_CFG)
        assert result.risk_score == 1.0
        assert result.action == "block"

    def test_escalation_fires_on_untrusted_plus_context(self):
        # Moderate signals + untrusted source + context fire → escalation
        l2  = make_l2(0.5, 0.5, 0.5, 0.5)
        l3  = make_l3(trust=0.0, drift_flag=1, register_flag=0)
        cfg = FusionConfig(escalation_mult=1.4, trust_threshold=0.5)
        r_with_escalation = compute_risk(l2, l3, cfg)

        # Same signals but trusted source → no escalation
        l3_trusted = make_l3(trust=1.0, drift_flag=1, register_flag=0)
        r_no_escalation = compute_risk(l2, l3_trusted, cfg)

        assert r_with_escalation.risk_score > r_no_escalation.risk_score

    def test_escalation_does_not_fire_on_trusted_source(self):
        l2 = make_l2(0.8, 0.8, 0.8, 0.8)
        l3 = make_l3(trust=1.0, drift_flag=1, register_flag=1)
        result = compute_risk(l2, l3, DEFAULT_CFG)
        assert result.signals["escalation_M"] == 1.0

    def test_escalation_does_not_fire_without_context_signal(self):
        # Untrusted source but no context signals → no escalation
        l2 = make_l2(0.8, 0.8, 0.8, 0.8)
        l3 = make_l3(trust=0.0, drift_flag=0, register_flag=0)
        result = compute_risk(l2, l3, DEFAULT_CFG)
        assert result.signals["escalation_M"] == 1.0

    def test_risk_score_capped_at_one(self):
        l2 = make_l2(1.0, 1.0, 1.0, 1.0)
        l3 = make_l3(trust=0.0, drift_flag=1, register_flag=1)
        cfg = FusionConfig(escalation_mult=2.0)
        result = compute_risk(l2, l3, cfg)
        assert result.risk_score <= 1.0

    def test_custom_weights_applied(self):
        # Give all weight to p_lr — only LR signal should matter
        cfg = FusionConfig(weights={
            "p_lr": 1.0, "p_rf": 0.0, "p_bilstm": 0.0,
            "p_simcse": 0.0, "drift_flag": 0.0, "register_flag": 0.0,
        })
        l2_high = make_l2(p_lr=1.0)
        l2_low  = make_l2(p_lr=0.0)
        l3      = make_l3()
        assert (compute_risk(l2_high, l3, cfg).risk_score >
                compute_risk(l2_low,  l3, cfg).risk_score)


# ── Tier and action routing ───────────────────────────────────────────────

class TestRouting:
    def test_low_risk_gives_pass(self):
        cfg    = FusionConfig(risk_thresholds={"low": 0.3, "medium": 0.6})
        l2, l3 = make_l2(0.1, 0.0, 0.0, 0.0), make_l3()
        result = compute_risk(l2, l3, cfg)
        assert result.action == "pass"
        assert result.risk_tier == "low"

    def test_medium_risk_gives_warn(self):
        cfg = FusionConfig(
            weights={"p_lr":1.0,"p_rf":0.0,"p_bilstm":0.0,
                     "p_simcse":0.0,"drift_flag":0.0,"register_flag":0.0},
            risk_thresholds={"low": 0.3, "medium": 0.6},
        )
        l2     = make_l2(p_lr=0.45)
        result = compute_risk(l2, make_l3(), cfg)
        assert result.action == "warn"
        assert result.risk_tier == "medium"

    def test_high_risk_gives_block(self):
        l2 = make_l2(1.0, 1.0, 1.0, 1.0)
        l3 = make_l3(trust=0.0, drift_flag=1, register_flag=1)  # context signals present
        result = compute_risk(l2, l3, DEFAULT_CFG)
        assert result.action == "block"
        assert result.risk_tier == "high"

    def test_route_returns_action_string(self):
        result = compute_risk(make_l2(), make_l3(), DEFAULT_CFG)
        assert route(result) in ("pass", "warn", "block")


# ── Explanation and signals ───────────────────────────────────────────────

class TestExplanation:
    def test_explanation_mentions_fired_signals(self):
        l2 = make_l2(p_lr=0.9)
        l3 = make_l3(drift_flag=1, drift_max=0.7)
        result = compute_risk(l2, l3, DEFAULT_CFG)
        assert "LR" in result.explanation
        assert "drift" in result.explanation

    def test_signals_dict_has_all_keys(self):
        result = compute_risk(make_l2(), make_l3(), DEFAULT_CFG)
        for key in ["p_lr","p_rf","p_bilstm","p_simcse",
                    "drift_flag","register_flag","trust_score",
                    "escalation_M","raw_score"]:
            assert key in result.signals

    def test_to_dict_serialisable(self):
        import json
        result = compute_risk(make_l2(0.5), make_l3(trust=0.0, drift_flag=1), DEFAULT_CFG)
        d = result.to_dict()
        json.dumps(d)   # should not raise


# ── Batch processing ──────────────────────────────────────────────────────

class TestBatch:
    def test_batch_length_matches_input(self):
        l2s = [make_l2(p_lr=float(i)/10) for i in range(5)]
        l3s = [make_l3() for _ in range(5)]
        results = batch_compute_risk(l2s, l3s, DEFAULT_CFG)
        assert len(results) == 5

    def test_summarise_actions_counts_correctly(self):
        results = [
            FusionResult(0.1,"low","pass",{},""),
            FusionResult(0.4,"medium","warn",{},""),
            FusionResult(0.8,"high","block",{},""),
            FusionResult(0.2,"low","pass",{},""),
        ]
        summary = summarise_actions(results)
        assert summary["counts"]["pass"]  == 2
        assert summary["counts"]["warn"]  == 1
        assert summary["counts"]["block"] == 1
        assert summary["total"]           == 4


# ── Weight tuning ─────────────────────────────────────────────────────────

class TestWeightTuning:
    def test_tune_weights_returns_all_signal_keys(self):
        from src.fusion_scoring.weight_tuning import tune_weights
        signals = [
            {"p_lr":0.9,"p_rf":0.8,"p_bilstm":0.85,"p_simcse":0.9,
             "drift_flag":1,"register_flag":1},
            {"p_lr":0.1,"p_rf":0.1,"p_bilstm":0.05,"p_simcse":0.1,
             "drift_flag":0,"register_flag":0},
        ] * 20
        labels  = np.array([1,0]*20)
        weights = tune_weights(signals, labels)
        for key in ["p_lr","p_rf","p_bilstm","p_simcse",
                    "drift_flag","register_flag"]:
            assert key in weights

    def test_tune_weights_sum_to_one(self):
        from src.fusion_scoring.weight_tuning import tune_weights
        signals = [
            {"p_lr":0.9,"p_rf":0.8,"p_bilstm":0.85,"p_simcse":0.9,
             "drift_flag":1,"register_flag":1},
            {"p_lr":0.1,"p_rf":0.1,"p_bilstm":0.05,"p_simcse":0.1,
             "drift_flag":0,"register_flag":0},
        ] * 20
        labels  = np.array([1,0]*20)
        weights = tune_weights(signals, labels)
        assert abs(sum(weights.values()) - 1.0) < 0.01
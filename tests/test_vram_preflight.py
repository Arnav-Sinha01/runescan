"""The 4 GB VRAM gate: estimate arithmetic and the refuse-before-load behaviour."""
import pytest

import translator_core as tc

GB = 1024**3


def test_estimate_adds_up_each_component():
    est = tc.estimate_vram_footprint(model_name="qwen3-vl-2b", model_size_bytes=int(1.9 * GB), num_ctx=2048,
                                     is_vision_model=True)
    expected = (int(1.9 * GB) + 2048 * tc._KV_CACHE_BYTES_PER_TOKEN + tc._VLM_VISION_OVERHEAD_BYTES
                + tc._RUNTIME_OVERHEAD_BYTES + int(int(1.9 * GB) * tc._SAFETY_MARGIN_RATIO))
    assert est.total_bytes == expected
    assert est.fits()
    assert est.headroom_bytes() > 0


def test_text_models_skip_vision_overhead():
    vlm = tc.estimate_vram_footprint(model_name="m", model_size_bytes=GB, num_ctx=1024, is_vision_model=True)
    txt = tc.estimate_vram_footprint(model_name="m", model_size_bytes=GB, num_ctx=1024, is_vision_model=False)
    assert vlm.total_bytes - txt.total_bytes == tc._VLM_VISION_OVERHEAD_BYTES


def test_7b_vision_model_does_not_fit_in_4gb():
    est = tc.estimate_vram_footprint(model_name="qwen2.5-vl-7b", model_size_bytes=int(4.7 * GB), num_ctx=2048,
                                     is_vision_model=True)
    assert not est.fits()


@pytest.mark.parametrize("quant,expected", [("Q4_K_M", 0.58), ("q8_0", 1.06), ("F16", 2.0), ("q4_k_xxl", 0.58), ("", 0.58)])
def test_quant_bytes_per_param(quant, expected):
    assert tc._quant_bytes_per_param(quant) == expected


@pytest.mark.parametrize("name,expected", [("qwen2.5-vl-3b", 3.0), ("gemma-3-4b-it", 4.0), ("llama-3.1-8b", 8.0), ("mystery", 0.0)])
def test_param_count_from_model_id(name, expected):
    assert tc._estimate_param_count_billions(name) == expected


def test_preflight_refuses_when_nothing_selected():
    with pytest.raises(tc.VramBudgetExceededError, match="no translator model"):
        tc.pre_flight_vram_check("  ")


def test_preflight_refuses_unknown_model(monkeypatch):
    monkeypatch.setattr(tc, "lookup_model_info", lambda name: None)
    with pytest.raises(tc.VramBudgetExceededError, match="not listed"):
        tc.pre_flight_vram_check("ghost-model")


def test_preflight_refuses_oversized_model_before_loading(monkeypatch):
    monkeypatch.setattr(tc, "lookup_model_info", lambda name: {"type": "vlm", "loaded_context_length": 0})
    monkeypatch.setattr(tc, "lookup_model_size_bytes", lambda name: int(5 * GB))
    with pytest.raises(tc.VramBudgetExceededError, match="exceeds"):
        tc.pre_flight_vram_check("big-vl-model", num_ctx=2048)


def test_preflight_passes_small_model(monkeypatch):
    monkeypatch.setattr(tc, "lookup_model_info", lambda name: {"type": "vlm", "loaded_context_length": 4096})
    monkeypatch.setattr(tc, "lookup_model_size_bytes", lambda name: int(1.9 * GB))
    est = tc.pre_flight_vram_check("qwen3-vl-2b")
    assert est.num_ctx == 4096  # uses the context LM Studio actually loaded
    assert est.is_vision_model

#!/usr/bin/env python
"""MuseGlimmer head transform, Liger FLCE/norm/GLU defaults, patched forward/backward parity, and packing isolation."""

import pytest
import torch
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration

from halo.models.head_transform import HeadTransform, verify_head_transform
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG, TINY_MUSE_GLIMMER_VISION_CONFIG
from tests.common.repo import probe_findings


def _tiny_config() -> MuseGlimmerConfig:
    return MuseGlimmerConfig(
        text_config=TINY_MUSE_GLIMMER_TEXT_CONFIG,
        vision_config=TINY_MUSE_GLIMMER_VISION_CONFIG,
        out_hidden_size=TINY_MUSE_GLIMMER_TEXT_CONFIG["hidden_size"],
        attn_implementation="eager",
    )


def test_muse_glimmer_head_transform_verifies():
    config = _tiny_config()
    verified = verify_head_transform(MuseGlimmerForConditionalGeneration, config)
    assert verified == HeadTransform(
        logit_scale=pytest.approx(TINY_MUSE_GLIMMER_TEXT_CONFIG["output_multiplier"]),
        softcap=pytest.approx(TINY_MUSE_GLIMMER_TEXT_CONFIG["final_logit_softcapping"]),
    )


def test_muse_glimmer_liger_applier_enables_flce_and_native_norm():
    script = """
import torch
import transformers.models.muse_glimmer.modeling_muse_glimmer as tmg
from transformers import MuseGlimmerConfig
from halo.model_loading.liger.dispatch import apply_liger_kernel, fused_loss_applied
from halo.model_loading.liger.fused_modules import native_rms_norm_forward
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG, TINY_MUSE_GLIMMER_VISION_CONFIG

cfg = MuseGlimmerConfig(
    text_config=TINY_MUSE_GLIMMER_TEXT_CONFIG,
    vision_config=TINY_MUSE_GLIMMER_VISION_CONFIG,
    out_hidden_size=TINY_MUSE_GLIMMER_TEXT_CONFIG["hidden_size"],
)
applied = apply_liger_kernel(cfg)
failures = []
if not applied or not applied.get("fused_linear_cross_entropy"):
    failures.append(f"expected fused_linear_cross_entropy=True, got {applied}")
if applied and applied.get("cross_entropy"):
    failures.append(f"expected cross_entropy=False, got {applied}")
if not fused_loss_applied(cfg):
    failures.append("fused_loss_applied(cfg) returned False")
if tmg.MuseGlimmerRMSNorm.forward is not native_rms_norm_forward:
    failures.append(f"unexpected MuseGlimmerRMSNorm.forward: {tmg.MuseGlimmerRMSNorm.forward}")
print("FAILURES:" + "|".join(failures))
"""
    failures = probe_findings(script, "FAILURES:")
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("dtype_name", ["float32", "bfloat16"])
def test_muse_glimmer_patched_forward_backward_parity(dtype_name):
    script = f"""
import torch
from transformers import MuseGlimmerConfig, MuseGlimmerForConditionalGeneration
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches
from tests.common.models import TINY_MUSE_GLIMMER_TEXT_CONFIG, TINY_MUSE_GLIMMER_VISION_CONFIG

dtype = torch.{dtype_name}
cfg = MuseGlimmerConfig(
    text_config=TINY_MUSE_GLIMMER_TEXT_CONFIG,
    vision_config=TINY_MUSE_GLIMMER_VISION_CONFIG,
    out_hidden_size=TINY_MUSE_GLIMMER_TEXT_CONFIG["hidden_size"],
    attn_implementation="eager",
)
torch.manual_seed(0)
ref = MuseGlimmerForConditionalGeneration(cfg).to(dtype).train()
for mod in ref.modules():
    if hasattr(mod, "weight") and mod.weight.shape == (TINY_MUSE_GLIMMER_TEXT_CONFIG["hidden_size"],):
        with torch.no_grad():
            mod.weight.normal_(std=0.1)

gen = torch.Generator().manual_seed(7)
input_ids = torch.randint(0, cfg.text_config.vocab_size, (2, 24), generator=gen)
labels = input_ids.clone()
labels[:, :4] = -100
ref_out = ref(input_ids=input_ids, labels=labels)
ref_out.loss.backward()
ref_grads = {{n: p.grad.detach().clone() for n, p in ref.named_parameters() if p.grad is not None}}

apply_muse_glimmer_patches()
patched = MuseGlimmerForConditionalGeneration(cfg).to(dtype).train()
patched.load_state_dict(ref.state_dict())
out = patched(input_ids=input_ids, labels=labels)
out.loss.backward()

atol = 1e-5 if dtype == torch.float32 else 2e-2
rtol = 1e-4 if dtype == torch.float32 else 2e-2
failures = []
if not torch.allclose(out.loss, ref_out.loss, atol=atol, rtol=rtol):
    failures.append(f"loss {{out.loss.item()}} vs {{ref_out.loss.item()}}")
if not torch.allclose(out.logits, ref_out.logits, atol=atol, rtol=rtol):
    diff = (out.logits - ref_out.logits).abs().max().item()
    failures.append(f"logits max diff {{diff}}")
for name, p in patched.named_parameters():
    if name not in ref_grads:
        continue
    if p.grad is None:
        failures.append(f"missing grad {{name}}")
        continue
    if not torch.allclose(p.grad, ref_grads[name], atol=atol, rtol=rtol):
        diff = (p.grad - ref_grads[name]).abs().max().item()
        failures.append(f"grad {{name}} max diff {{diff}}")
print("FAILURES:" + "|".join(failures))
"""
    failures = probe_findings(script, "FAILURES:")
    assert not failures, "\n".join(failures)


def test_muse_glimmer_packing_isolation():
    cfg = _tiny_config()
    torch.manual_seed(0)
    model = MuseGlimmerForConditionalGeneration(cfg).float().eval()
    doc1 = torch.tensor([[5, 9, 13, 21, 34, 55, 89, 144]], dtype=torch.long)
    doc2_a = torch.tensor([[3, 7, 11, 17, 19, 23, 29, 31]], dtype=torch.long)
    doc2_b = torch.tensor([[41, 43, 47, 53, 59, 61, 67, 71]], dtype=torch.long)
    pos = torch.cat([torch.arange(8), torch.arange(8)]).unsqueeze(0)
    with torch.no_grad():
        logits_a = model(input_ids=torch.cat([doc1, doc2_a], dim=1), position_ids=pos).logits[:, :8]
        logits_b = model(input_ids=torch.cat([doc1, doc2_b], dim=1), position_ids=pos).logits[:, :8]
    torch.testing.assert_close(logits_a, logits_b, atol=0.0, rtol=0.0)


def test_muse_glimmer_text_only_image_hidden_states_property():
    script = """
import transformers.models.muse_glimmer.modeling_muse_glimmer as tmg
from halo.models.families.muse_glimmer import apply_muse_glimmer_patches

apply_muse_glimmer_patches()
out = tmg.MuseGlimmerModelOutputWithPast(image_outputs=None)
failures = []
if out.image_hidden_states is not None:
    failures.append(f"expected None image_hidden_states, got {out.image_hidden_states}")
print("FAILURES:" + "|".join(failures))
"""
    failures = probe_findings(script, "FAILURES:")
    assert not failures, "\n".join(failures)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))

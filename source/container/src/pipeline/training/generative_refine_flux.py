# MIT License
#
# Copyright (c) 2025 Amazon.com, Inc. or its affiliates. All Rights Reserved.
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY
#
# The guidance in FluxRepainter.repaint() (certainty-masked replacement of the
# clean-image estimate, the per-step mask schedule and the warp blend) is adapted from
# FreeFix (https://github.com/hyzhou404/FreeFix, ours/schedulers/
# flow_match_euler_discrete_scheduler.py and ours/refine_by_flux.py):
#
#   MIT License
#   Copyright (c) 2024 X-Dimensional Representations Lab (X-D Lab) of Zhejiang University
#
#   Permission is hereby granted, free of charge, to any person obtaining a copy
#   of this software and associated documentation files (the "Software"), to deal
#   in the Software without restriction, including without limitation the rights
#   to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
#   copies of the Software, and to permit persons to whom the Software is
#   furnished to do so, subject to the following conditions:
#
#   The above copyright notice and this permission notice shall be included in all
#   copies or substantial portions of the Software.
#
#   THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
#   IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
#   FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
#   AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
#   LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
#   OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
#   SOFTWARE.

"""Certainty-guided repainting of splat renders with FLUX.2 [klein], for generative_refine.py.

FreeFix repaints a render of a novel view with FLUX.1-dev (a non-commercial model): the
render's latents are noised to `strength` of the schedule and denoised. At every step the
model's clean-image estimate x0 is replaced by the render's latents where the splat is
certain (mask 1 keeps the render). Early steps use a loose certainty map and later steps
stricter ones. For every view but the first, the first half of the steps also pulls the
opaque part towards the render ("warp").

Here the same guidance runs on FLUX.2 [klein] 4B Base (Black Forest Labs; weights and its
Qwen3 text encoder are Apache-2.0) through the stock diffusers Flux2KleinPipeline:
- the start latents are passed in (`latents`), and the schedule is the last `strength`
  part of the full one (`sigmas`, shifted with the pipeline's own `mu`);
- the x0 replacement happens in a wrapper around `scheduler.step`: the wrapper turns the
  fused x0 back into the velocity the Euler step expects, so the scheduler's bookkeeping
  is unchanged;
- klein's reference-image conditioning gets the training photos closest to the view, so
  the repainted part follows the captured scene even with a generic prompt.

The prompt is encoded once with the text encoder, which is then freed; only the
transformer and the VAE stay loaded.
"""

import gc
import time

import numpy as np
import torch
import torch.nn.functional as F

MODEL_ID = "black-forest-labs/FLUX.2-klein-base-4B"
MODEL_REVISION = "a3b4f4849157f664bdbc776fd7453c2783562f4d"  # Hugging Face commit (pinned)
DEFAULT_PROMPT = ("A sharp, photorealistic photo of this place, consistent with the reference "
                  "photos: the same materials, colours and lighting.")


def _log(msg):
    print(f"[Generative-Refine] {msg}", flush=True)


def _dtype_kwargs(dtype):
    """from_pretrained's dtype argument: `dtype` from diffusers 0.43 (which deprecates
    `torch_dtype`), `torch_dtype` before."""
    try:
        import diffusers
        from packaging import version
        if version.parse(diffusers.__version__) >= version.parse("0.43"):
            return {"dtype": dtype}
    except Exception:  # noqa: BLE001 - fall back to the long-standing argument
        pass
    return {"torch_dtype": dtype}


def empirical_mu(image_seq_len, num_steps):
    """The resolution-dependent schedule shift Flux2KleinPipeline uses."""
    try:
        from diffusers.pipelines.flux2.pipeline_flux2_klein import compute_empirical_mu
    except ImportError:  # same formula as diffusers 0.37
        compute_empirical_mu = None
    if compute_empirical_mu is not None:
        return float(compute_empirical_mu(image_seq_len=image_seq_len, num_steps=num_steps))
    a1, b1 = 8.73809524e-05, 1.89833333
    a2, b2 = 0.00016927, 0.45666666
    if image_seq_len > 4300:
        return float(a2 * image_seq_len + b2)
    m_200 = a2 * image_seq_len + b2
    m_10 = a1 * image_seq_len + b1
    a = (m_200 - m_10) / 190.0
    return float(a * num_steps + (m_200 - 200.0 * a))


def patchify(latents):
    """(B, C, H, W) -> (B, 4C, H/2, W/2), as Flux2KleinPipeline._patchify_latents."""
    b, c, h, w = latents.shape
    latents = latents.view(b, c, h // 2, 2, w // 2, 2).permute(0, 1, 3, 5, 2, 4)
    return latents.reshape(b, c * 4, h // 2, w // 2)


def pack(latents):
    """(B, C, h, w) -> (B, h*w, C) tokens in row-major order, as the pipeline packs them."""
    return latents.flatten(2).transpose(1, 2)


def latent_mask(mask, h, w):
    """(H, W) map in [0, 1] -> (1, h*w, 1), averaged over each latent cell."""
    m = F.interpolate(mask[None, None].float(), size=(h, w), mode="area")
    return m.flatten(2).transpose(1, 2)


def fuse_x0(x0, prior, mask, alpha, guide, warp):
    """FreeFix's fuse_latents: mask 1 keeps the render (prior); the warp step pulls the rest
    towards the render where it is opaque."""
    warped = prior * alpha + x0 * (1.0 - alpha) if warp else None
    if guide and warp:
        return prior * mask + (1.0 - mask) * (0.8 * warped + 0.2 * x0)
    if guide:
        return prior * mask + (1.0 - mask) * x0
    if warp:
        return 0.8 * warped + 0.2 * x0
    return x0


class FluxRepainter:
    """FLUX.2 [klein] with FreeFix's certainty guidance."""

    def __init__(self, pipe, prompt_embeds, negative_prompt_embeds, device="cuda",
                 offload=False, log=_log):
        self.pipe = pipe
        self.prompt_embeds = prompt_embeds
        self.negative_prompt_embeds = negative_prompt_embeds
        self.device = torch.device(device)
        self.offload = bool(offload)
        self.log = log
        self.pipe.set_progress_bar_config(disable=True)
        if not self.offload:
            self.pipe.to(self.device)

    @classmethod
    def load(cls, prompt, device="cuda", model_id=MODEL_ID, revision=MODEL_REVISION,
             dtype=torch.bfloat16, offload=False, log=_log, pipeline_cls=None):
        """Encode the prompt with the text encoder, free it, then load the transformer and
        the VAE. Weights come from the Hugging Face cache (downloaded on first use)."""
        if pipeline_cls is None:
            from diffusers import Flux2KleinPipeline as pipeline_cls
        device = torch.device(device)
        t0 = time.time()
        log(f"FLUX.2 [klein]: encoding the prompt with {model_id}@{str(revision)[:7]}'s text encoder")
        enc = pipeline_cls.from_pretrained(model_id, revision=revision, transformer=None,
                                           vae=None, **_dtype_kwargs(dtype))
        enc.text_encoder.to(device)
        with torch.no_grad():
            prompt_embeds, _ = enc.encode_prompt(prompt=prompt, device=device)
            negative_embeds, _ = enc.encode_prompt(prompt="", device=device)
        del enc
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        log("FLUX.2 [klein]: loading the transformer and the VAE")
        pipe = pipeline_cls.from_pretrained(model_id, revision=revision, text_encoder=None,
                                            tokenizer=None, **_dtype_kwargs(dtype))
        repainter = cls(pipe, prompt_embeds, negative_embeds, device, offload, log)
        log(f"FLUX.2 [klein] ready in {time.time() - t0:.0f} s"
            + (" (kept on the CPU between views)" if repainter.offload else ""))
        return repainter

    def to_device(self):
        if self.offload:
            self.pipe.to(self.device)

    def release(self):
        if self.offload:
            self.pipe.to("cpu")
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()

    def encode_image(self, image):
        """(H, W, 3) float image in [0, 1] -> normalized, patchified latents (1, 128, H/16, W/16),
        as Flux2KleinPipeline._encode_vae_image (with the latent distribution's mode)."""
        vae = self.pipe.vae
        x = image.permute(2, 0, 1)[None].to(self.device, vae.dtype) * 2.0 - 1.0
        lat = patchify(vae.encode(x).latent_dist.mode()).float()
        mean = vae.bn.running_mean.view(1, -1, 1, 1).to(self.device, torch.float32)
        var = vae.bn.running_var.view(1, -1, 1, 1).to(self.device, torch.float32)
        return (lat - mean) / torch.sqrt(var + vae.config.batch_norm_eps)

    @torch.no_grad()
    def repaint(self, image, certainties, alpha, first, references=None, strength=0.8,
                num_steps=40, guidance_scale=4.0, generator=None, c_schedule=(0.3, 0.9, 1.0),
                guide_ratio=1.0, warp_ratio=0.5):
        """Repaint the uncertain part of a render.

        image: (H, W, 3) float in [0, 1], the render with its empty part filled.
        certainties: (H, W) maps, loosest first, one per c_schedule entry; 1 keeps the render.
        alpha: (H, W) render opacity, used by the warp blend (not on the first view).
        references: PIL images that condition the model (the nearest photos), or None.
        H and W must be multiples of 16. Returns a uint8 (H, W, 3) image."""
        pipe = self.pipe
        H, W = alpha.shape
        if H % 16 or W % 16:
            raise ValueError(f"render size {W}x{H} is not a multiple of 16")
        if len(certainties) != len(c_schedule):
            raise ValueError(f"{len(certainties)} certainty maps for {len(c_schedule)} schedule entries")
        self.to_device()
        dev = self.device
        prior = self.encode_image(image)                      # (1, 128, h, w)
        h, w = prior.shape[-2:]
        prior_tokens = pack(prior)                            # (1, h*w, 128)
        masks = [latent_mask(c.to(dev), h, w) for c in certainties]
        alpha_tokens = latent_mask(alpha.to(dev), h, w)

        # The last `strength` part of the full schedule, shifted like the full one.
        n = int(num_steps)
        m = max(1, min(n, int(n * strength)))
        sigmas = np.linspace(1.0, 1.0 / n, n)[n - m:].tolist()
        mu = empirical_mu(h * w, n)
        probe = type(pipe.scheduler).from_config(pipe.scheduler.config)
        probe.set_timesteps(sigmas=sigmas, mu=mu, device=dev)
        sigma0 = float(probe.sigmas[0])
        noise = torch.randn(prior.shape, generator=generator, dtype=torch.float32).to(dev)
        latents = (1.0 - sigma0) * prior + sigma0 * noise

        thresholds = [int(m * c) for c in c_schedule]
        guide_until = m * guide_ratio
        warp_until = -1 if first else m * warp_ratio
        scheduler = pipe.scheduler
        original_step = scheduler.step
        calls = {"k": 0}

        def guided_step(model_output, timestep, sample, *args, **kwargs):
            k = calls["k"]
            calls["k"] = k + 1
            guide, warp = k < guide_until, k < warp_until
            if not (guide or warp):
                return original_step(model_output, timestep, sample, *args, **kwargs)
            idx = scheduler.step_index
            if idx is None:
                idx = scheduler.begin_index or 0
            sigma = scheduler.sigmas[idx].to(sample.device, torch.float32)
            xs = sample.float()
            x0 = xs - sigma * model_output.float()
            j = next((j for j, t in enumerate(thresholds) if k < t), len(masks) - 1)
            x0 = fuse_x0(x0, prior_tokens, masks[j], alpha_tokens, guide, warp)
            velocity = ((xs - x0) / sigma).to(model_output.dtype)
            return original_step(velocity, timestep, sample, *args, **kwargs)

        scheduler.step = guided_step
        try:
            out = pipe(image=list(references) if references else None, prompt=None,
                       prompt_embeds=self.prompt_embeds,
                       negative_prompt_embeds=self.negative_prompt_embeds,
                       height=H, width=W, num_inference_steps=n, sigmas=sigmas,
                       guidance_scale=guidance_scale, generator=generator,
                       latents=latents.to(pipe.transformer.dtype), output_type="np")
        finally:
            scheduler.__dict__.pop("step", None)
        if calls["k"] != m:
            self.log(f"warning: {calls['k']} guided steps for a {m}-step schedule")
        image_out = np.asarray(out.images[0], dtype=np.float32)
        return np.clip(np.round(image_out * 255.0), 0, 255).astype(np.uint8)

"""Load the π0.5 policy with its processors, and record activations at inference steps.

Activations are captured with forward hooks, which need `compile_model=False`.
Per inference step the recorder keeps:

- `vlm`: (18, 4, 2048) VLM prefix residual stream after each layer, mean-pooled four
  ways (POOLS): all real tokens, agentview image tokens, wrist image tokens, and
  language tokens (instruction plus the state written into the prompt).
- `embed`: (4, 2048) the initial tokens presented to Gemma, i.e. the input to VLM layer 0
  (image tokens from SigLIP + projector, language token embeddings), pooled the same four ways.
- `expert`: (3, 50, 1024) action-expert residual stream after EXPERT_LAYERS at the
  final denoising step, one vector per action token (not pooled).
- `chunk`: (50, 7) the action chunk in the policy's normalized action space.
- `infer_ms`: GPU time of the inference call.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import torch

POLICY_PATH = "lerobot/pi05_libero_finetuned_v044"
POOLS = ("global", "agentview", "wrist", "text")
EXPERT_LAYERS = (5, 11, 17)


@dataclass
class PolicyBundle:
    policy: torch.nn.Module
    preprocessor: object
    postprocessor: object
    env_preprocessor: object
    env_postprocessor: object


def load_policy(suite: str, path: str = POLICY_PATH, device: str = "cuda", compile_model: bool = False) -> PolicyBundle:
    """Build the policy and processors the same way lerobot-eval does. Compilation is off unless
    asked for: activation hooks need it off, so it is on only for the latency run (scripts/latency.py)."""
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
    from lerobot.envs.factory import make_env_pre_post_processors
    from lerobot.policies.factory import make_policy, make_pre_post_processors

    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True

    cfg = PreTrainedConfig.from_pretrained(path)
    cfg.pretrained_path = path
    cfg.compile_model = compile_model
    cfg.device = device
    env_cfg = LiberoEnvConfig(task=suite)
    policy = make_policy(cfg=cfg, env_cfg=env_cfg)
    policy.eval()
    pre, post = make_pre_post_processors(
        policy_cfg=cfg,
        pretrained_path=path,
        preprocessor_overrides={
            "device_processor": {"device": str(policy.config.device)},
            "rename_observations_processor": {"rename_map": {}},
        },
    )
    env_pre, env_post = make_env_pre_post_processors(env_cfg=env_cfg, policy_cfg=cfg)
    return PolicyBundle(policy, pre, post, env_pre, env_post)


def _masked_mean(h: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean of h (B, L, D) over positions where mask (B, L) is true, in float32."""
    m = mask.to(torch.float32).unsqueeze(-1)
    return (h.to(torch.float32) * m).sum(1) / m.sum(1).clamp(min=1.0)


class ActivationRecorder:
    """Hooks the policy so every inference call appends one record to `self.records`."""

    def __init__(self, policy, expert_layers: tuple[int, ...] = EXPERT_LAYERS):
        self.policy = policy
        self.expert_layers = expert_layers
        self.records: list[dict] = []
        model = policy.model
        lm = model.paligemma_with_expert.paligemma.model.language_model
        expert = model.paligemma_with_expert.gemma_expert.model
        self.n_vlm_layers = len(lm.layers)
        self._masks: dict[str, torch.Tensor] | None = None
        self._vlm: list[torch.Tensor | None] = [None] * self.n_vlm_layers
        self._embed: torch.Tensor | None = None
        self._expert: dict[int, torch.Tensor] = {}

        orig_embed_prefix = model.embed_prefix

        def embed_prefix(images, img_masks, tokens, masks):
            embs, pad_masks, att_masks = orig_embed_prefix(images, img_masks, tokens, masks)
            self._masks = self._segment_masks(pad_masks, n_images=len(images), n_lang=tokens.shape[1])
            return embs, pad_masks, att_masks

        model.embed_prefix = embed_prefix

        # Pre-hook: sees exactly what enters layer 0, after any scaling Gemma applies to the embeddings.
        lm.layers[0].register_forward_pre_hook(self._embed_hook, with_kwargs=True)
        for i, layer in enumerate(lm.layers):
            layer.register_forward_hook(self._vlm_hook(i))
        for i in expert_layers:
            expert.layers[i].register_forward_hook(self._expert_hook(i))

        orig_predict = policy.predict_action_chunk

        def predict_action_chunk(batch, **kwargs):
            self._vlm = [None] * self.n_vlm_layers
            self._embed = None
            self._expert = {}
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            chunk = orig_predict(batch, **kwargs)
            torch.cuda.synchronize()
            infer_ms = (time.perf_counter() - t0) * 1000.0
            self.records.append(self._collect(chunk, infer_ms))
            return chunk

        policy.predict_action_chunk = predict_action_chunk

    @staticmethod
    def _segment_masks(pad_masks: torch.Tensor, n_images: int, n_lang: int) -> dict[str, torch.Tensor]:
        """Token masks for each pool. Prefix layout: n_images image blocks, then language tokens.

        Image order follows the policy config: agentview (`image`), wrist (`image2`),
        then the empty camera, whose tokens are padding.
        """
        pad = pad_masks.bool()
        total = pad.shape[1]
        n_img = (total - n_lang) // n_images
        assert n_img * n_images + n_lang == total, (total, n_images, n_lang)
        assert n_images == 3 and not pad[:, 2 * n_img : 3 * n_img].any(), "expected the third camera to be empty"

        def block(start: int, stop: int) -> torch.Tensor:
            m = torch.zeros_like(pad)
            m[:, start:stop] = pad[:, start:stop]
            return m

        return {
            "global": pad,
            "agentview": block(0, n_img),
            "wrist": block(n_img, 2 * n_img),
            "text": block(n_images * n_img, total),
        }

    def _embed_hook(self, _module, args, kwargs):
        h = args[0] if args else kwargs["hidden_states"]
        self._embed = torch.stack([_masked_mean(h, self._masks[p]) for p in POOLS], dim=1)

    def _vlm_hook(self, i: int):
        def hook(_module, _inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            self._vlm[i] = torch.stack([_masked_mean(h, self._masks[p]) for p in POOLS], dim=1)

        return hook

    def _expert_hook(self, i: int):
        chunk_size = self.policy.config.chunk_size

        def hook(_module, _inputs, output):
            h = output[0] if isinstance(output, tuple) else output
            # Overwritten at each denoising step, so after inference it holds the final step.
            self._expert[i] = h[:, -chunk_size:].detach()

        return hook

    def _collect(self, chunk: torch.Tensor, infer_ms: float) -> dict:
        assert all(v is not None for v in self._vlm), "a VLM layer hook did not fire"
        assert self._embed is not None, "the layer-0 input hook did not fire"
        vlm = torch.stack(self._vlm, dim=1)  # (B, layers, pools, D)
        expert = torch.stack([self._expert[i] for i in self.expert_layers], dim=1)  # (B, 3, 50, D)
        return {
            "vlm": vlm[0].to(torch.float16).cpu().numpy(),
            "embed": self._embed[0].to(torch.float16).cpu().numpy(),
            "expert": expert[0].to(torch.float16).cpu().numpy(),
            "chunk": chunk[0].to(torch.float32).cpu().numpy(),
            "infer_ms": infer_ms,
        }

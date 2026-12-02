"""Lazy CUDA singleton for the DINOv3 ViT-L/16 encoder used by DINO-Reg.

This method utilizes DINOv3, developed by Meta AI, licensed under the DINOv3
License Agreement. A copy of that license is at ``LICENSE.md`` in this folder.

Weights are the Hugging Face ``facebook/dinov3-vitl16-pretrain-lvd1689m``
snapshot, stored under ``Documents/Aurora AI Models/foundation/dinov3_vitl16``.
"""

from __future__ import annotations

import os

from ..aiModels.foundation_models import DINOV3_ID, ModelMissingError, resolve_model_path

PATCH_SIZE = 16
HF_MODEL_ID = "facebook/dinov3-vitl16-pretrain-lvd1689m"

_MODEL = None
_DEVICE = None


class DinoRegError(RuntimeError):
    """Raised when DINO-Reg cannot run (no CUDA, missing checkpoint, load failure)."""


def default_checkpoint_path() -> str:
    """Resolved DINOv3 snapshot directory under Documents/Aurora AI Models/foundation."""
    return str(resolve_model_path(DINOV3_ID))


# Older imports treated this as a path string; resolve at call time like MedSAM2.
DEFAULT_CHECKPOINT = default_checkpoint_path


def ensure_dino_reg_cuda(allow_cpu: bool = False):
    """Fail fast if CUDA is unavailable. Does not load the model.

    Returns the ``torch.device`` DINO-Reg will run on: CUDA, else the Apple GPU
    (MPS) on a Mac. With ``allow_cpu`` (the user confirmed the slow CPU run in
    the UI) a machine with neither gets the CPU; otherwise DinoRegError carries
    ``code`` = CPU_FALLBACK_CODE so the UI can offer that choice. See
    ``pipeline/torchCompute.py``. (Name kept for existing imports.)
    """
    from ..torchCompute import select_torch_device

    return select_torch_device(
        "DINO-Reg", DinoRegError, allow_cpu=allow_cpu, allow_mps=True,
    )


def dino_reg_device():
    """Device of the loaded DINOv3 model (else the best available: CUDA, MPS, CPU)."""
    import torch

    from ..torchCompute import mps_available

    if _DEVICE is not None:
        return _DEVICE
    if torch.cuda.is_available():
        return torch.device("cuda", 0)
    return torch.device("mps") if mps_available() else torch.device("cpu")


def dino_reg_precision(device) -> str:
    """Numeric precision of the DINOv3 encoder on ``device`` (for provenance)."""
    import torch

    # float16 autocast is only used on CUDA, where it is fast and well supported.
    # MPS and CPU run float32: fewer unsupported-op surprises, same as the model.
    kind = torch.device(device).type
    if kind == "cuda":
        return "float16 autocast"
    if kind == "mps":
        # Read into Methods by reportVariables.formatRigidComputeClause:
        # "computed on the Apple GPU (MPS) in float32 (exact attention in query blocks)".
        return "float32 (exact attention in query blocks)"
    return "float32"


# --- Query-chunked attention for the Apple GPU (MPS) -------------------------
# PyTorch's MPS scaled_dot_product_attention has no memory-efficient kernel:
# it builds the whole (batch x 16 heads x N x N) float32 score matrix of every
# layer at once, N = number of tokens. For pass-2 DINO-Reg grids that is
#   112x96 -> N = 10,757 -> 7.4 GB per slice per layer (plus the softmax copy)
#    80x70 -> N =  5,605 -> 2.0 GB
# which a 16 GB Mac (unified memory, shared with the engine's volumes) cannot
# hold, while CUDA's flash / memory-efficient kernels never materialise it.
# Seen 2026-11-12: every pass-2 grid ran out of memory on a 16 GB Mac.
#
# The fix computes attention in blocks of query rows. Softmax normalises each
# query row over all keys independently, so
#     softmax(Q K^T * s) V  ==  concat_i softmax(Q_i K^T * s) V
# exactly (all keys and values are used for every block; nothing is
# approximated). Only floating-point summation order inside the matmul kernels
# can differ from a single call (float32 rounding level). Peak memory per layer
# drops from heads*N*N to heads*rows*N floats. Used on MPS only; CUDA and the
# CPU keep PyTorch's own SDPA kernels, which already stream the computation.
MPS_ATTENTION_IMPLEMENTATION = "aurora_query_chunked_sdpa"
# Budget for one block's score matrix (float32). 256 MB keeps the 112x96 grid
# at ~1 GB peak per layer including the softmax copy and the matmul output.
ATTENTION_CHUNK_BYTES = 256 * 1024 ** 2


def query_chunk_rows(batch, heads, n_keys, element_size, chunk_bytes=None):
    """Query rows per block so one (batch, heads, rows, n_keys) score block fits
    ``chunk_bytes`` (default: ATTENTION_CHUNK_BYTES, read at call time)."""
    if chunk_bytes is None:
        chunk_bytes = ATTENTION_CHUNK_BYTES
    per_row = max(1, int(batch) * int(heads) * int(n_keys) * int(element_size))
    return max(1, int(chunk_bytes) // per_row)


def query_chunked_sdpa_attention(
    module,
    query,
    key,
    value,
    attention_mask,
    dropout=0.0,
    scaling=None,
    is_causal=None,
    **kwargs,
):
    """Transformers attention function: exact SDPA, computed in query-row blocks.

    Same signature and return value as ``transformers.integrations.
    sdpa_attention.sdpa_attention_forward`` (query/key/value are (B, H, N, D);
    returns ((B, N, H, D) output, None)). DINOv3 is a non-causal encoder
    without an attention mask; a causal module, a mask that cannot be split
    by query rows, or a short sequence goes through the stock SDPA function.
    """
    import torch.nn.functional as F
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    b, h, n_q, _d = query.shape
    n_k = int(key.shape[2])
    causal = bool(is_causal) if is_causal is not None else bool(getattr(module, "is_causal", False))
    mask_splittable = attention_mask is None or (
        attention_mask.dim() == 4 and int(attention_mask.shape[-2]) in (1, n_q)
    )
    rows = query_chunk_rows(b, h, n_k, query.element_size())
    if causal or not mask_splittable or rows >= n_q:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask,
            dropout=dropout, scaling=scaling, is_causal=is_causal, **kwargs,
        )

    # Output written block by block into one (B, N, H, Dv) buffer: the same
    # layout sdpa_attention_forward returns, without a concatenated copy.
    out = query.new_empty((b, n_q, h, int(value.shape[-1])))
    for s in range(0, n_q, rows):
        e = min(n_q, s + rows)
        mask = attention_mask
        if mask is not None and int(mask.shape[-2]) == n_q:
            mask = mask[..., s:e, :]
        block = F.scaled_dot_product_attention(
            query[:, :, s:e, :],
            key,
            value,
            attn_mask=mask,
            dropout_p=dropout,
            scale=scaling,
            is_causal=False,
        )
        out[:, s:e] = block.transpose(1, 2)
        del block
    return out, None


def _register_query_chunked_attention():
    """Make ``MPS_ATTENTION_IMPLEMENTATION`` a valid ``attn_implementation`` name."""
    from transformers import AttentionInterface

    AttentionInterface.register(MPS_ATTENTION_IMPLEMENTATION, query_chunked_sdpa_attention)


class _Dinov3PatchEncoder:
    """HF DINOv3 backbone with DINOv2-style ``forward_features`` patch tokens."""

    def __init__(self, backbone):
        self.backbone = backbone
        self.patch_size = int(getattr(backbone.config, "patch_size", PATCH_SIZE))

    def eval(self):
        self.backbone.eval()
        return self

    def to(self, device):
        self.backbone.to(device)
        return self

    def parameters(self):
        return self.backbone.parameters()

    def forward_features(self, pixel_values):
        h = int(pixel_values.shape[-2])
        w = int(pixel_values.shape[-1])
        n_patches = (h // self.patch_size) * (w // self.patch_size)
        outputs = self.backbone(pixel_values=pixel_values)
        hidden = outputs.last_hidden_state
        prefix = int(hidden.shape[1]) - n_patches
        if prefix < 0:
            raise RuntimeError(
                f"DINOv3 sequence length {hidden.shape[1]} < expected {n_patches} patches "
                f"for {h}x{w} (patch={self.patch_size})"
            )
        return {"x_norm_patchtokens": hidden[:, prefix:, :]}


def get_dino_model(checkpoint_path: str | None = None, allow_cpu: bool = False):
    """Return ``(model, device)``, loading once per process.

    ``allow_cpu``: load on the CPU when no CUDA device is usable (user opt-in).
    """
    global _MODEL, _DEVICE
    if _MODEL is not None:
        return _MODEL, _DEVICE

    device = ensure_dino_reg_cuda(allow_cpu=allow_cpu)

    try:
        from transformers import AutoModel
    except ImportError as exc:
        raise DinoRegError(
            "DINO-Reg requires the `transformers` package to load DINOv3. "
            "Install with: pip install 'transformers>=4.56.0'"
        ) from exc

    weights_dir = checkpoint_path or default_checkpoint_path()
    if os.path.isfile(weights_dir):
        weights_dir = os.path.dirname(weights_dir)
    config_path = os.path.join(weights_dir, "config.json")
    weight_files = (
        os.path.join(weights_dir, "model.safetensors"),
        os.path.join(weights_dir, "pytorch_model.bin"),
    )
    if not os.path.isfile(config_path) or not any(os.path.isfile(p) for p in weight_files):
        raise DinoRegError(
            "DINO-Reg requires the DINOv3 snapshot. "
            "Download it in Settings > General > AI models. "
            f"Expected config.json and model.safetensors under {weights_dir}."
        ) from ModelMissingError(DINOV3_ID)

    # Apple GPU: exact attention in query-row blocks (see query_chunked_sdpa_attention);
    # CUDA and the CPU keep the default ("sdpa").
    load_kwargs = {}
    if device.type == "mps":
        _register_query_chunked_attention()
        load_kwargs["attn_implementation"] = MPS_ATTENTION_IMPLEMENTATION

    try:
        backbone = AutoModel.from_pretrained(
            weights_dir,
            local_files_only=True,
            trust_remote_code=False,
            **load_kwargs,
        )
        patch = int(getattr(backbone.config, "patch_size", PATCH_SIZE))
        if patch != PATCH_SIZE:
            raise DinoRegError(
                f"Expected DINOv3 patch_size={PATCH_SIZE}, got {patch}"
            )
        model = _Dinov3PatchEncoder(backbone)
    except DinoRegError:
        raise
    except Exception as exc:
        raise DinoRegError(
            f"DINO-Reg could not load DINOv3 ({HF_MODEL_ID}) from {weights_dir}: {exc}"
        ) from exc

    model.to(device)
    model.eval()
    for param in model.parameters():
        param.requires_grad_(False)

    _MODEL = model
    _DEVICE = device
    attn = getattr(backbone.config, "_attn_implementation", None) or "sdpa"
    print(f"DINOv3 {HF_MODEL_ID} loaded from {weights_dir} on {device} (attention: {attn})")
    return _MODEL, _DEVICE


def get_dinov2_model(checkpoint_path: str | None = None):
    """Deprecated alias; DINOv3 is the encoder."""
    return get_dino_model(checkpoint_path)

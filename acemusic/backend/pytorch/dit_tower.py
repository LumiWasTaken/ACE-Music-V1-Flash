# Notice of Modification: Modified from upstream ACE-Music/ACE-Music-V1-Flash for ACE-Music-Studio (2026).
"""Run the Flash text and diffusion towers with Transformers' Qwen3.5 layers."""

from importlib.util import find_spec
import inspect
import os

import torch
from torch.nn import functional as F
from torch import nn
from transformers import Qwen3_5TextConfig
from transformers.models.qwen3_5 import modeling_qwen3_5 as qwen

from ...dit_refiner import MISSING_REFINER
from ...host.accelerator import is_gpu_type


def _implementation(function):
    """The function a Transformers hub-kernel wrapper actually calls."""
    try:
        nonlocals = inspect.getclosurevars(function).nonlocals
    except TypeError:
        return function
    return nonlocals.get("implementation", function)


def kernel_name(function):
    """Name the kernel that runs, e.g. `fla.ops...chunk_gated_delta_rule`, not the wrapper."""
    implementation = _implementation(function)
    # A Transformers hub kernel resolves to a `Func` object rather than a plain function,
    # and reading `__name__` on it reaches nn.Module.__getattr__, which raises. Naming the
    # kernel is only for the `gdn_backend` and `conv_backend` metrics, so fall back to the
    # type instead of failing the whole DiT load.
    name = getattr(implementation, "__name__", None) or type(implementation).__name__
    module = getattr(implementation, "__module__", None) or "?"
    return f"{module}.{name}"


def load_kernels(device):
    """Use the upstream GDN kernels for the requested execution device.

    MUSA counts as a GPU here: causal-conv1d builds for it and flash-linear-attention's
    Triton kernels compile for it, and ``host/accelerator`` adds ``musa`` to the device
    list Transformers checks before dispatching to them. A device without a fused kernel
    (the CPU, Metal) keeps the reference recurrence.

    On NVIDIA Blackwell CUDA without the compiled ``causal_conv1d`` extension (or on any
    CUDA host with ``ACEMUSIC_FLA_CAUSAL_CONV1D=1``), ``flash-linear-attention``'s Triton
    ``causal_conv1d`` replaces the slow PyTorch depthwise-conv fallback; set
    ``ACEMUSIC_FLA_CAUSAL_CONV1D=0`` to opt out. On MUSA the GDN is additionally capped to a
    chunk size fla computes correctly (:func:`cap_gdn_chunk_size`).
    """
    if is_gpu_type(device.type):
        install_fla_causal_conv1d(device)
        cap_gdn_chunk_size(device)
        return qwen.causal_conv1d_fn, getattr(qwen, "chunk_gated_delta_rule", None) or qwen.torch_chunk_gated_delta_rule
    return None, qwen.torch_chunk_gated_delta_rule


_fla_conv_installed = False


def _is_blackwell_cuda(device) -> bool:
    """True on NVIDIA CUDA Blackwell GPUs (sm_10x / sm_12x), excluding ROCm/HIP."""
    if device.type != "cuda" or getattr(torch.version, "hip", None):
        return False
    try:
        major, _ = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    return major in (10, 12)


def _should_use_fla_causal_conv1d(device) -> bool:
    """Gate the Triton ``causal_conv1d`` swap to Blackwell CUDA by default, with an env switch.

    ``ACEMUSIC_FLA_CAUSAL_CONV1D=0`` disables the swap everywhere; ``=1`` enables it on any
    CUDA host without the compiled ``causal_conv1d`` extension.
    """
    if device.type != "cuda" or find_spec("causal_conv1d") is not None:
        return False
    env = os.environ.get("ACEMUSIC_FLA_CAUSAL_CONV1D")
    if env is not None:
        return env == "1"
    return _is_blackwell_cuda(device)


def install_fla_causal_conv1d(device):
    """Install ``fla``'s Triton ``causal_conv1d`` when gated on and C++ ``causal_conv1d`` is absent."""
    global _fla_conv_installed
    if _fla_conv_installed or not _should_use_fla_causal_conv1d(device):
        return False
    try:
        from fla.modules.causal_conv1d import causal_conv1d as fla_causal_conv1d
    except Exception:
        try:
            from fla.modules.convolution import causal_conv1d as fla_causal_conv1d
        except Exception:
            return False
    original = qwen.causal_conv1d_fn

    def fla_triton_causal_conv1d(hidden_states, weight, bias=None, activation=None, **kwargs):
        if not getattr(hidden_states, "is_cuda", False):
            if original is not None:
                return original(hidden_states, weight, bias=bias, activation=activation, **kwargs)
            seq_len = hidden_states.shape[-1]
            out = F.conv1d(
                hidden_states.to(weight.dtype),
                weight=weight.unsqueeze(1),
                bias=bias,
                padding=weight.shape[-1] - 1,
                groups=hidden_states.shape[1],
            )[..., :seq_len]
            if activation in ("silu", "swish"):
                out = F.silu(out)
            return out.to(hidden_states.dtype)
        out, _ = fla_causal_conv1d(
            hidden_states.transpose(1, 2).contiguous(),
            weight=weight,
            bias=bias,
            activation=activation,
            backend="triton",
        )
        return out.transpose(1, 2)

    fla_triton_causal_conv1d.__name__ = "causal_conv1d"
    fla_triton_causal_conv1d.__module__ = getattr(fla_causal_conv1d, "__module__", "fla.modules.causal_conv1d")
    qwen.causal_conv1d_fn = fla_triton_causal_conv1d
    _fla_conv_installed = True
    return True


def _cpu_gated_delta_rule(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    chunk_size: int = 64,
) -> torch.Tensor:
    """Pure-PyTorch chunked gated delta rule for CPU tensors (avoids Triton pointer errors without monkeypatching)."""
    initial_dtype = query.dtype
    batch_size, sequence_length, _, k_head_dim = key.shape
    num_v_heads, v_head_dim = value.shape[-2:]
    q_f, k_f, v_f, beta_f, decay = [
        x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
        for x in (query, key, value, beta, g)
    ]
    q_f = F.normalize(q_f, p=2.0, dim=-1, eps=1e-6) * (k_head_dim ** -0.5)
    k_f = F.normalize(k_f, p=2.0, dim=-1, eps=1e-6)

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size
    if pad_size:
        q_f, k_f, v_f = (F.pad(x, (0, 0, 0, pad_size)) for x in (q_f, k_f, v_f))
        beta_f, decay = (F.pad(x, (0, pad_size)) for x in (beta_f, decay))

    num_chunks = (sequence_length + pad_size) // chunk_size
    v_beta = v_f * beta_f.unsqueeze(-1)
    k_beta = k_f * beta_f.unsqueeze(-1)
    q_f, k_f, k_beta, v_beta = [
        x.reshape(x.shape[0], x.shape[1], num_chunks, chunk_size, x.shape[-1])
        for x in (q_f, k_f, k_beta, v_beta)
    ]
    decay = decay.reshape(decay.shape[0], decay.shape[1], num_chunks, chunk_size)
    upper_mask = torch.ones(chunk_size, chunk_size, dtype=torch.bool, device=q_f.device).triu(1)
    cum_decay = decay.cumsum(dim=3)
    pairwise_decay = (cum_decay.unsqueeze(4) - cum_decay.unsqueeze(3)).masked_fill(upper_mask, float("-inf")).exp()

    ut_system = (k_beta @ k_f.transpose(-1, -2)) * pairwise_decay
    intra_attn = (q_f @ k_f.transpose(-1, -2)) * pairwise_decay
    decayed_k_beta = k_beta * cum_decay.exp().unsqueeze(-1)
    new_values = torch.linalg.solve_triangular(ut_system, v_beta, upper=False, unitriangular=True)
    k_cumdecay = torch.linalg.solve_triangular(ut_system, decayed_k_beta, upper=False, unitriangular=True)

    state = torch.zeros((batch_size, num_v_heads, k_head_dim, v_head_dim), dtype=new_values.dtype, device=new_values.device)
    out = torch.zeros_like(new_values)
    q_f = q_f * cum_decay.exp().unsqueeze(-1)
    k_f = k_f * (cum_decay[..., -1:] - cum_decay).exp().unsqueeze(-1)
    chunk_decay = cum_decay[..., -1].exp()[..., None, None]

    for i in range(num_chunks):
        v_new = new_values[:, :, i] - k_cumdecay[:, :, i] @ state
        out[:, :, i] = (q_f[:, :, i] @ state) + (intra_attn[:, :, i] @ v_new)
        state = state * chunk_decay[:, :, i] + k_f[:, :, i].transpose(-1, -2) @ v_new

    out = out.reshape(batch_size, num_v_heads, -1, v_head_dim)[:, :, :sequence_length]
    return out.transpose(1, 2).to(initial_dtype, memory_format=torch.contiguous_format)


def _cpu_gdn_mixer_and_query(mixer, hidden: torch.Tensor, mask: torch.Tensor | None = None):
    """Run `Qwen3_5GatedDeltaNet` on CPU at the call site without touching `transformers` globals."""
    if mask is not None and mask.shape[1] == hidden.shape[1]:
        hidden = (hidden * mask[:, :, None]).to(hidden.dtype)
    bsz, seq_len, _ = hidden.shape
    mixed_qkv = mixer.in_proj_qkv(hidden).transpose(1, 2)
    z = mixer.in_proj_z(hidden).reshape(bsz, seq_len, -1, mixer.head_v_dim)
    b = mixer.in_proj_b(hidden)
    a = mixer.in_proj_a(hidden)

    conv = mixer.conv1d
    mixed_qkv = F.silu(F.conv1d(mixed_qkv, conv.weight, conv.bias, padding=conv.padding, groups=mixer.conv_dim)[..., :seq_len])
    mixed_qkv = mixed_qkv.transpose(1, 2)
    q_raw, k_raw, v_raw = torch.split(mixed_qkv, [mixer.key_dim, mixer.key_dim, mixer.value_dim], dim=-1)
    q_k = q_raw.reshape(bsz, seq_len, -1, mixer.head_k_dim)
    k_k = k_raw.reshape(bsz, seq_len, -1, mixer.head_k_dim)
    v_v = v_raw.reshape(bsz, seq_len, -1, mixer.head_v_dim)

    beta = b.sigmoid()
    g = -mixer.A_log.float().exp() * F.softplus(a.float() + mixer.dt_bias)
    rep = mixer.num_v_heads // mixer.num_k_heads
    q_exp = q_k.repeat_interleave(rep, dim=2) if rep > 1 else q_k
    k_exp = k_k.repeat_interleave(rep, dim=2) if rep > 1 else k_k

    core_out = _cpu_gated_delta_rule(q_exp, k_exp, v_v, g=g, beta=beta)
    core_out = mixer.norm(core_out.reshape(-1, mixer.head_v_dim), z.reshape(-1, mixer.head_v_dim)).reshape(bsz, seq_len, -1)
    return mixer.out_proj(core_out), q_k


def _cpu_gdn_decoder_layer(layer, hidden: torch.Tensor, attention_mask: torch.Tensor | None = None) -> torch.Tensor:
    normed = layer.input_layernorm(hidden)
    mixed, _ = _cpu_gdn_mixer_and_query(layer.linear_attn, normed, mask=attention_mask)
    residual = hidden + mixed
    return residual + layer.mlp(layer.post_attention_layernorm(residual))


#: The chunk size fla's GDN computes correctly on Moore Threads GPUs.
MUSA_GDN_CHUNK_SIZE = 16

#: The chunk size this process has capped the GDN to; ``None`` until it is installed.
_gdn_chunk_size = None


def _fla_delta_rule():
    """fla's chunked delta rule, bypassing Transformers' keyword-filtering wrapper."""
    try:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule
    except Exception:
        # Without fla the wrapper's own torch fallback runs; it is exact at every size.
        return None
    return chunk_gated_delta_rule


def cap_gdn_chunk_size(device):
    """Keep fla's GDN on the chunk size it computes correctly on this device.

    fla 0.6.1's chunked delta rule on Moore Threads reproduces the delta-rule recurrence to
    0.14% with 16-token chunks, but is off by 12%, 23% and 27% with 32 and 64 as the
    forgetting gate weakens (``g`` below about -0.01). Only those two sizes take the fused
    hierarchical triangular solve, and a trained model's gate sits in that weak-decay
    regime, so the default of 64 makes every text condition and every DiT window wrong.
    16-token chunks are also no slower here (0.83 s against 0.93 s for one 768-frame
    window on an MTT S5000), so the cap costs nothing.

    Transformers' Qwen3.5 layer calls the module-level ``torch_chunk_gated_delta_rule``,
    and that hub-kernel wrapper drops ``chunk_size`` while it filters keyword arguments
    against fla's ``(*args, **kwargs)`` signature. The replacement therefore calls fla
    directly for tensors on this device and defers to the original wrapper otherwise, so
    host tensors keep its torch fallback. Installed once per process; returns the chunk
    size in force, or None when this device keeps fla's default.
    """
    if device.type != "musa":
        return None
    global _gdn_chunk_size
    if _gdn_chunk_size is not None:
        return _gdn_chunk_size
    rule = _fla_delta_rule()
    if rule is None:
        return None
    original = qwen.torch_chunk_gated_delta_rule

    def capped(*args, **kwargs):
        """Run the GDN with the capped chunk size on this device."""
        tensors = [value for value in (*args, *kwargs.values()) if hasattr(value, "device")]
        if not tensors or tensors[0].device.type != device.type:
            return original(*args, **kwargs)
        kwargs["chunk_size"] = MUSA_GDN_CHUNK_SIZE
        return rule(*args, **kwargs)

    capped.__name__ = f"chunk_gated_delta_rule_chunk{MUSA_GDN_CHUNK_SIZE}"
    capped.__qualname__ = capped.__name__
    qwen.torch_chunk_gated_delta_rule = capped
    _gdn_chunk_size = MUSA_GDN_CHUNK_SIZE
    return _gdn_chunk_size


def _load_refiner_buffers(layers, state, bidirectional):
    """Bind the complete refiner to the existing native layers."""
    fields = {
        "refiner_key": ((16, 2048), torch.bfloat16),
        "refiner_value": ((16, 2048), torch.bfloat16),
        "refiner_scale": ((), torch.float32),
    }
    present = {key for key in state if key.rsplit(".", 1)[-1] in fields}
    if not present:
        if bidirectional:
            raise ValueError(MISSING_REFINER)
        return False
    expected = {f"layers.{i}.{name}" for i in range(18, 24) for name in fields}
    if not bidirectional or len(layers) != 24 or present != expected:
        raise ValueError("Expected refiner buffers only on DiT layers 18 through 23")
    for index in range(18, 24):
        for name, (shape, dtype) in fields.items():
            tensor = state[f"layers.{index}.{name}"]
            if tensor.shape != shape or tensor.dtype != dtype or not torch.isfinite(tensor).all():
                raise ValueError(f"Invalid refiner buffer layers.{index}.{name}")
            layers[index].register_buffer(name, tensor)
    return True


def _apply_reverse(tensor: torch.Tensor, reverse: torch.Tensor | None) -> torch.Tensor:
    """Apply either a shared 1D `[L]` or per-sample 2D `[B, L]` involution along sequence dim 1."""
    if reverse is None:
        return tensor
    if reverse.ndim == 1:
        return tensor[:, reverse]
    idx = reverse.view(reverse.shape[0], reverse.shape[1], *([1] * (tensor.ndim - 2))).expand_as(tensor)
    return tensor.gather(1, idx)


def _gdn_with_query(mixer, hidden, mask=None):
    """Return native full-sequence GDN output and recover its post-convolution query."""
    if hidden.device.type == "cpu":
        return _cpu_gdn_mixer_and_query(mixer, hidden, mask=mask)
    output = mixer(hidden, attention_mask=mask)
    if mask is not None:
        hidden = (hidden * mask[:, :, None]).to(hidden.dtype)
    # The upstream GDN exposes only its output. Recover the query channels alone,
    # leaving the recurrence, gates, output projection and kernel dispatch to Transformers.
    width = mixer.key_dim
    projected = F.linear(hidden, mixer.in_proj_qkv.weight[:width]).transpose(1, 2)
    conv = mixer.conv1d
    bias = None if conv.bias is None else conv.bias[:width]
    kernel = getattr(mixer, "causal_conv1d_fn", qwen.causal_conv1d_fn)
    if kernel is None:
        q = F.conv1d(projected, conv.weight[:width], bias, padding=conv.padding, groups=width)
        q = F.silu(q[..., :hidden.shape[1]])
    else:
        q = kernel(projected, conv.weight[:width, 0], bias, activation=mixer.activation)
    return output, q.transpose(1, 2).reshape(*hidden.shape[:2], -1, mixer.head_k_dim)


def _self_attn_with_optional_erg(mixer, hidden, positions, mask, erg_scale=None):
    """Run `Qwen3_5Attention` with optional per-batch-row ERG query scaling (`[B]`) and return `(out, rotated_q)`."""
    input_shape = hidden.shape[:-1]
    hidden_shape = (*input_shape, -1, mixer.head_dim)
    query_states, gate = torch.chunk(
        mixer.q_proj(hidden).view(*input_shape, -1, mixer.head_dim * 2), 2, dim=-1
    )
    gate = gate.reshape(*input_shape, -1)
    query_states = mixer.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
    key_states = mixer.k_norm(mixer.k_proj(hidden).view(hidden_shape)).transpose(1, 2)
    value_states = mixer.v_proj(hidden).view(hidden_shape).transpose(1, 2)

    cos, sin = positions
    query_states, key_states = qwen.apply_rotary_pos_emb(query_states, key_states, cos, sin)
    rotated_query = query_states.transpose(1, 2)

    q_for_attn = (
        query_states * erg_scale.view(-1, 1, 1, 1).to(dtype=query_states.dtype)
        if erg_scale is not None
        else query_states
    )
    attn_fn = qwen.ALL_ATTENTION_FUNCTIONS.get_interface(
        mixer.config._attn_implementation, qwen.eager_attention_forward
    )
    attn_output, _ = attn_fn(
        mixer,
        q_for_attn,
        key_states,
        value_states,
        mask,
        dropout=0.0 if not mixer.training else mixer.attention_dropout,
        scaling=mixer.scaling,
    )
    attn_output = attn_output.reshape(*input_shape, -1).contiguous()
    attn_output = attn_output * torch.sigmoid(gate)
    return mixer.o_proj(attn_output), rotated_query


def _attention_with_query(mixer, hidden, positions, mask, erg_scale=None):
    """Keep the native attention dispatch and recover the rotated query for the audio read."""
    if erg_scale is not None:
        return _self_attn_with_optional_erg(mixer, hidden, positions, mask, erg_scale=erg_scale)
    output, _ = mixer(hidden, position_embeddings=positions, attention_mask=mask)
    projected = mixer.q_proj(hidden).reshape(*hidden.shape[:2], -1, 2 * mixer.head_dim)
    query = mixer.q_norm(projected[..., :mixer.head_dim]).transpose(1, 2)
    query, _ = qwen.apply_rotary_pos_emb(query, query, *positions)
    return output, query.transpose(1, 2)


_FLASH_ATTENTION = None
_FLASH_ATTENTION_KNOWN = False


def _flash_attention():
    """``flash_attn.flash_attn_func`` when the package is installed, else None.

    Resolved once and cached: this is read for every refiner layer of every sampling step.
    ``importlib`` keeps the import out of the module's static imports, since the package is
    absent on the devices that run SDPA (Metal, Moore Threads without it, the CPU).
    """
    global _FLASH_ATTENTION, _FLASH_ATTENTION_KNOWN
    if not _FLASH_ATTENTION_KNOWN:
        _FLASH_ATTENTION_KNOWN = True
        if find_spec("flash_attn") is not None:
            import importlib

            _FLASH_ATTENTION = getattr(importlib.import_module("flash_attn"), "flash_attn_func", None)
    return _FLASH_ATTENTION


def _refiner_attention(query, keys, values, attention):
    """Attend the audio rows to the learned refiner rows, on the backbone's own kernel.

    The main layers let Transformers pick the implementation once, when the tower is built:
    FlashAttention 2 when it is installed, SDPA otherwise. This read uses the same one, so a
    card that runs the backbone on a fused kernel runs the refiner on it too.

    The query here is a slice of a transposed projection, so it and the broadcast rows are
    made contiguous first: fused kernels validate strides and reject a sliced view (muDNN's
    flash SDPA fails with "Validate q stride"). The refiner rows are expanded to the batch
    for the same reason, rather than left to broadcast.

    ``query`` is ``[batch, heads, rows, dim]``; the returned tensor has that shape.
    """
    batch = query.shape[0]
    flash = _flash_attention() if attention == "flash_attention_2" else None
    if flash is not None:
        # flash_attn_func reads [batch, length, heads, dim] with one batch per input.
        key_rows = keys.unsqueeze(0).expand(batch, -1, -1, -1).transpose(1, 2).contiguous()
        value_rows = values.unsqueeze(0).expand(batch, -1, -1, -1).transpose(1, 2).contiguous()
        attended = flash(query.transpose(1, 2).contiguous(), key_rows, value_rows)
        return attended.transpose(1, 2)
    return F.scaled_dot_product_attention(
        query.contiguous(),
        keys.unsqueeze(0).expand(batch, -1, -1, -1).contiguous(),
        values.unsqueeze(0).expand(batch, -1, -1, -1).contiguous(),
    )


def _refiner_layer(
    layer, hidden, positions, mask, reverse, audio_start, attention="sdpa", gdn_mask=None, erg_scale=None
):
    """Run one native DiT layer and apply the upstream refiner attention on audio positions."""
    normalized = layer.input_layernorm(hidden)
    if hasattr(layer, "self_attn"):
        mixed, query = _attention_with_query(layer.self_attn, normalized, positions, mask, erg_scale=erg_scale)
    else:
        scan = _apply_reverse(normalized, reverse)
        mixed, query = _gdn_with_query(layer.linear_attn, scan, mask=gdn_mask)
        if reverse is not None:
            mixed, query = _apply_reverse(mixed, reverse), _apply_reverse(query, reverse)

    heads, width = query.shape[-2:]
    keys = layer.refiner_key.unflatten(-1, (heads, width)).transpose(0, 1)
    values = layer.refiner_value.unflatten(-1, (heads, width)).transpose(0, 1)
    if isinstance(audio_start, torch.Tensor):
        pos_idx = torch.arange(query.shape[1], device=query.device).unsqueeze(0)
        is_aud = pos_idx >= audio_start.to(device=query.device).unsqueeze(1)
        refined = _refiner_attention(query.transpose(1, 2), keys, values, attention).transpose(1, 2).flatten(2)
        delta = (layer.refiner_scale * refined).to(mixed.dtype) * is_aud.unsqueeze(-1).to(mixed.dtype)
        residual = hidden + mixed + delta
    else:
        refined = (
            _refiner_attention(query[:, audio_start:].transpose(1, 2), keys, values, attention)
            .transpose(1, 2)
            .flatten(2)
        )
        audio = mixed[:, audio_start:] + (layer.refiner_scale * refined).to(mixed.dtype)
        residual = hidden + torch.cat((mixed[:, :audio_start], audio), dim=1)
    return residual + layer.mlp(layer.post_attention_layernorm(residual))


class Tower(nn.Module):
    """Load the checkpoint into Qwen3.5 decoder layers and apply the trained audio directions."""

    def __init__(self, spec, state, norm, device, *, bidirectional, kernels):
        super().__init__()
        # FlashAttention 2 is used on CUDA/ROCm when installed; MUSA and other devices use SDPA.
        attention = "flash_attention_2" if device.type == "cuda" and find_spec("flash_attn") else "sdpa"
        config = Qwen3_5TextConfig.from_dict(dict(spec), attn_implementation=attention)
        # The refiner read below attends on this same implementation.
        self.attention = getattr(config, "_attn_implementation", attention)
        self.bidirectional = bidirectional
        with torch.device("meta"):
            self.layers = nn.ModuleList(
                qwen.Qwen3_5DecoderLayer(config, index) for index in range(config.num_hidden_layers)
            )
            self.norm = qwen.Qwen3_5RMSNorm(config.hidden_size, config.rms_norm_eps)
            for layer in self.layers:
                if hasattr(layer, "self_attn"):
                    layer.self_attn.is_causal = not bidirectional
                else:
                    gdn = layer.linear_attn
                    # Older Transformers versions expose kernels on each layer.
                    # Newer releases dispatch inside the upstream forward.
                    if hasattr(gdn, "chunk_gated_delta_rule"):
                        gdn.causal_conv1d_fn, gdn.chunk_gated_delta_rule = kernels
                    # The trained layer applies the unfused Qwen gate norm after the recurrence.
                    gdn.norm = qwen.Qwen3_5RMSNormGated(gdn.head_v_dim, eps=config.rms_norm_eps)

        self.has_refiner = _load_refiner_buffers(self.layers, state, bidirectional)
        self.load_state_dict({**state, "norm.weight": norm}, assign=True, strict=True)
        with torch.device(device):
            self.rotary = qwen.Qwen3_5TextRotaryEmbedding(config)
        if not is_gpu_type(device.type):
            for layer in self.layers:
                if hasattr(layer, "linear_attn"):
                    gdn = layer.linear_attn

                    def _bind_cpu_forward(m):
                        def _cpu_fwd(hidden_states, cache_params=None, attention_mask=None, **_kw):
                            out, _ = _cpu_gdn_mixer_and_query(m, hidden_states, mask=attention_mask)
                            return out

                        return _cpu_fwd

                    gdn.forward = _bind_cpu_forward(gdn)
        self.requires_grad_(False)
        self.eval()

    def positions(self, length, dtype):
        """Use the same position on all three Qwen rotary axes for a single song."""
        device = self.rotary.inv_freq.device
        ids = torch.arange(length, device=device)[None, :].expand(3, 1, length)
        return self.rotary(torch.empty(0, device=device, dtype=dtype), ids)

    def positions_batched(self, pos_ids_2d: torch.Tensor, dtype: torch.dtype):
        """Compute rotary `(cos, sin)` `[B, L_max, rot_dim]` for batched `[B, L_max]` position IDs."""
        device = self.rotary.inv_freq.device
        ids = pos_ids_2d.to(device=device, dtype=torch.long).unsqueeze(0).expand(3, -1, -1)
        return self.rotary(torch.empty(0, device=device, dtype=dtype), ids)

    def forward(
        self,
        hidden,
        positions,
        mask=None,
        reverse=None,
        audio_start=None,
        *,
        erg_scale: torch.Tensor | None = None,
        erg_layers: tuple[int, ...] = (11, 15, 19),
    ):
        """Alternate GDN scan direction on the backbone and leave the text encoders causal."""
        if self.has_refiner and audio_start is None:
            raise ValueError("Refiner DiT layers require the native audio start position")

        attn_mask = None
        gdn_mask = None
        pad_keep_3d = None
        if mask is not None:
            if mask.ndim == 2:
                if not bool(mask.all()):
                    mask_bool = mask.to(dtype=torch.bool, device=hidden.device)
                    gdn_mask = mask_bool
                    attn_mask = (
                        mask_bool if self.attention == "flash_attention_2" else mask_bool[:, None, None, :]
                    )
                    pad_keep_3d = mask_bool.unsqueeze(-1).to(dtype=hidden.dtype)
            else:
                attn_mask = mask

        for index, layer in enumerate(self.layers):
            layer_erg = erg_scale if (erg_scale is not None and index in erg_layers) else None
            if self.has_refiner and index >= 18:
                direction = reverse if index % 2 and hasattr(layer, "linear_attn") else None
                hidden = _refiner_layer(
                    layer,
                    hidden,
                    positions,
                    attn_mask,
                    direction,
                    audio_start,
                    self.attention,
                    gdn_mask=gdn_mask,
                    erg_scale=layer_erg,
                )
            elif hasattr(layer, "self_attn"):
                if layer_erg is not None:
                    normalized = layer.input_layernorm(hidden)
                    mixed, _ = _self_attn_with_optional_erg(
                        layer.self_attn, normalized, positions, attn_mask, erg_scale=layer_erg
                    )
                    residual = hidden + mixed
                    hidden = residual + layer.mlp(layer.post_attention_layernorm(residual))
                else:
                    hidden = layer(hidden, position_embeddings=positions, attention_mask=attn_mask)
            elif self.bidirectional and index % 2:
                # Only GDN mixes positions here. The residual, norms and MLP are
                # position-wise, so running the entire layer in scan order is equivalent.
                # The involution reverses valid rows and leaves padding in its original place.
                rev_h = _apply_reverse(hidden, reverse)
                if hidden.device.type == "cpu":
                    out_h = _cpu_gdn_decoder_layer(layer, rev_h, attention_mask=gdn_mask)
                else:
                    out_h = layer(rev_h, position_embeddings=positions, attention_mask=gdn_mask)
                hidden = _apply_reverse(out_h, reverse)
            else:
                if hidden.device.type == "cpu":
                    hidden = _cpu_gdn_decoder_layer(layer, hidden, attention_mask=gdn_mask)
                else:
                    hidden = layer(hidden, position_embeddings=positions, attention_mask=gdn_mask)

            if pad_keep_3d is not None:
                hidden = hidden * pad_keep_3d

        out = self.norm(hidden)
        if pad_keep_3d is not None:
            out = out * pad_keep_3d
        return out

import os
from collections import namedtuple
from functools import wraps

import torch
import torch.nn.functional as F
from packaging import version
from torch import einsum, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

# constants

FlashAttentionConfig = namedtuple(
    "FlashAttentionConfig", ["enable_flash", "enable_math", "enable_mem_efficient"]
)
CUDA_SDPA_MAX_BATCH_SIZE = 65535
CUDNN_FIRST_BACKENDS = [
    SDPBackend.CUDNN_ATTENTION,
    SDPBackend.FLASH_ATTENTION,
    SDPBackend.EFFICIENT_ATTENTION,
    SDPBackend.MATH,
]

# helpers


def exists(val):
    return val is not None


def default(v, d):
    return v if exists(v) else d


def once(fn):
    called = False

    @wraps(fn)
    def inner(x):
        nonlocal called
        if called:
            return
        called = True
        return fn(x)

    return inner


def import_pope():
    """Load PoPE_pytorch only for models that use it: it pulls in einx and torch._dynamo."""
    try:
        import PoPE_pytorch
    except Exception as exc:
        raise ImportError("PoPE requested but PoPE_pytorch is not installed") from exc
    return PoPE_pytorch


print_once = once(print)
print_sage_attention_once = once(print)
print_attention_split_once = once(print)

# main class


class Attend(nn.Module):
    # Upstream tries cuDNN's kernel first at inference. It is off here because it
    # changes which kernel, and so which rounding, existing models run with.
    prefer_cudnn = False

    def __init__(
        self,
        dropout=0.0,
        flash=False,
        scale=None,
        sage_attention=False,
    ):
        super().__init__()
        self.scale = scale
        self.dropout = dropout
        self.attn_dropout = nn.Dropout(dropout)

        self.flash = flash
        self.sage_attention = sage_attention
        self._sageattn = None
        assert not (
            flash and version.parse(torch.__version__) < version.parse("2.0.0")
        ), "in order to use flash attention, you must be using pytorch 2.0 or above"

        # determine efficient attention configs for cuda and cpu

        self.cpu_config = FlashAttentionConfig(True, True, True)
        self.cuda_config = None

        if not torch.cuda.is_available() or not flash:
            return

        if torch.version.hip is not None:
            print_once(
                "ROCm/HIP GPU detected, enabling flash, mem efficient, and math attention if input tensor is on cuda"
            )
            self.cuda_config = FlashAttentionConfig(True, True, True)
            return

        device_properties = torch.cuda.get_device_properties(torch.device("cuda"))
        device_version = version.parse(
            f"{device_properties.major}.{device_properties.minor}"
        )

        if device_version >= version.parse("8.0"):
            if os.name == "nt":
                print_once(
                    "Windows OS detected, using math or mem efficient attention if input tensor is on cuda"
                )
                self.cuda_config = FlashAttentionConfig(False, True, True)
            else:
                print_once(
                    "GPU Compute Capability equal or above 8.0, using flash attention if input tensor is on cuda"
                )
                self.cuda_config = FlashAttentionConfig(True, False, False)
        else:
            print_once(
                "GPU Compute Capability below 8.0, using math or mem efficient attention if input tensor is on cuda"
            )
            self.cuda_config = FlashAttentionConfig(False, True, True)

    def flash_attn(self, q, k, v):
        is_cuda = q.is_cuda

        if exists(self.scale):
            default_scale = q.shape[-1] ** -0.5
            q = q * (self.scale / default_scale)

        # Check if there is a compatible device for flash attention

        config = self.cuda_config if is_cuda else self.cpu_config

        if is_cuda and self.prefer_cudnn and not self.training:
            kernels = sdpa_kernel(CUDNN_FIRST_BACKENDS, set_priority=True)
        else:
            kernels = torch.backends.cuda.sdp_kernel(**config._asdict())

        # pytorch 2.0 flash attn: q, k, v, mask, dropout, softmax_scale

        with kernels:
            dropout_p = self.dropout if self.training else 0.0
            # RoFormer packs audio batch * STFT frames into the attention batch.
            # CUDA fused SDPA kernels cannot launch a grid with batch > 65535.
            if is_cuda and q.shape[0] > CUDA_SDPA_MAX_BATCH_SIZE:
                print_attention_split_once(
                    f"Splitting CUDA attention batch {q.shape[0]} into batches of "
                    f"at most {CUDA_SDPA_MAX_BATCH_SIZE}; keeping fused attention enabled"
                )
                out = torch.cat(
                    [
                        F.scaled_dot_product_attention(
                            q_part, k_part, v_part, dropout_p=dropout_p
                        )
                        for q_part, k_part, v_part in zip(
                            q.split(CUDA_SDPA_MAX_BATCH_SIZE),
                            k.split(CUDA_SDPA_MAX_BATCH_SIZE),
                            v.split(CUDA_SDPA_MAX_BATCH_SIZE),
                        )
                    ],
                    dim=0,
                )
            else:
                out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)

        return out

    def sage_attn(self, q, k, v):
        if self._sageattn is None:
            try:
                from sageattention import sageattn
            except ImportError as exc:
                raise ImportError(
                    "sage_attention=True requires the optional sageattention package."
                ) from exc

            self._sageattn = sageattn

        print_sage_attention_once(
            f"Using SageAttention for MSST attention on {q.device} with dtype {q.dtype}"
        )
        return self._sageattn(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            tensor_layout="HND",
            is_causal=False,
            sm_scale=default(self.scale, q.shape[-1] ** -0.5),
        )

    def forward(self, q, k, v):
        """
        einstein notation
        b - batch
        h - heads
        n, i, j - sequence length (base sequence length, source, target)
        d - feature dimension
        """

        scale = default(self.scale, q.shape[-1] ** -0.5)

        if self.sage_attention:
            if not q.is_cuda:
                raise RuntimeError("sage_attention=True requires CUDA tensors.")
            if self.training:
                raise RuntimeError(
                    "sage_attention=True is only supported in eval mode."
                )
            if q.dtype not in (torch.float16, torch.bfloat16):
                raise RuntimeError(
                    "sage_attention=True requires float16 or bfloat16 attention tensors."
                )
            if k.dtype != q.dtype or v.dtype != q.dtype:
                raise RuntimeError(
                    "sage_attention=True requires q, k, and v to have the same dtype."
                )
            return self.sage_attn(q, k, v)

        if self.flash:
            return self.flash_attn(q, k, v)

        # similarity

        sim = einsum("b h i d, b h j d -> b h i j", q, k) * scale

        # attention

        attn = sim.softmax(dim=-1)
        attn = self.attn_dropout(attn)

        # aggregate values

        out = einsum("b h i j, b h j d -> b h i d", attn, v)

        return out

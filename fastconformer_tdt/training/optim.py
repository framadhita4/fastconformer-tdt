"""MuonP (PolarExpress orthogonalized momentum + hybrid AdamW) and LR schedulers."""

import math
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR, OneCycleLR

# Quintic minimax polynomial coefficients from NoahAmsel/PolarExpress
# ("The Polar Express: Optimal Matrix Sign Methods and Their Application to the Muon Algorithm"),
# with 1.01 safety factor applied to pre-steady-state steps for bfloat16 stability.
_POLAR_EXPRESS_RAW_COEFFS: Tuple[Tuple[float, float, float], ...] = (
    (8.28721201814563, -23.595886519098837, 17.300387312530933),
    (4.107059111542203, -2.9478499167379106, 0.5448431082926601),
    (3.9486908534822946, -2.908902115962949, 0.5518191394370137),
    (3.3184196573706015, -2.488488024314874, 0.51004894012372),
    (2.300652019954817, -1.6689039845747493, 0.4188073119525673),
    (1.891301407787398, -1.2679958271945868, 0.37680408948524835),
    (1.8750014808534479, -1.2500016453999487, 0.3750001645474248),
    (1.875, -1.25, 0.375),
)

POLAR_EXPRESS_COEFFS: Tuple[Tuple[float, float, float], ...] = tuple(
    [(a / 1.01, b / (1.01**3), c / (1.01**5)) for (a, b, c) in _POLAR_EXPRESS_RAW_COEFFS[:-1]]
    + [_POLAR_EXPRESS_RAW_COEFFS[-1]]
)

_DEFAULT_NON_MUON_MODULE_NAMES: Tuple[str, ...] = (
    "input_linear",
    "enc_proj",
    "pred_proj",
    "joint_out",
    "b_proj",
    "w_proj",
    "g_a_proj",
    "g_b_proj",
    "o_gate_proj",
    "q_conv",
    "k_conv",
    "v_conv",
    "depthwise_conv",
    "lm_head",
    "lm_proj",
    "ctc_head",
    "out",
    "out_mid",
)


def polar_express(grad: torch.Tensor, steps: int = 5) -> torch.Tensor:
    """Compute the approximate polar factor U V^T of a >=2D matrix via PolarExpress iterations."""
    if grad.ndim < 2:
        raise ValueError(f"polar_express requires at least a 2D tensor, got shape {tuple(grad.shape)}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")

    # Turing (e.g. T4 sm_75) lacks native bf16 Tensor Cores; use fp32 there and bf16 on sm_80+.
    if grad.is_cuda:
        major, _ = torch.cuda.get_device_capability(grad.device)
        compute_dtype = torch.bfloat16 if major >= 8 else torch.float32
    else:
        compute_dtype = torch.float32
    x = grad.to(dtype=compute_dtype)
    transposed = grad.size(-2) > grad.size(-1)
    if transposed:
        x = x.mT

    x = x / (x.norm(dim=(-2, -1), keepdim=True) * 1.01 + 1e-7)

    num_pre = len(POLAR_EXPRESS_COEFFS)
    for step_idx in range(steps):
        a, b, c = POLAR_EXPRESS_COEFFS[step_idx] if step_idx < num_pre else POLAR_EXPRESS_COEFFS[-1]
        gram = x @ x.mT
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x

    if transposed:
        x = x.mT
    return x.to(dtype=grad.dtype)


def _collect_special_param_ids(model: nn.Module) -> Tuple[set, set]:
    from fastconformer_tdt.models.gdn2 import RMSNorm

    norm_param_ids = set()
    emb_param_ids = set()
    for module in model.modules():
        if isinstance(module, (nn.LayerNorm, nn.BatchNorm1d, nn.GroupNorm, RMSNorm)):
            for p in module.parameters(recurse=False):
                norm_param_ids.add(id(p))
        elif isinstance(module, nn.Embedding):
            for p in module.parameters(recurse=False):
                emb_param_ids.add(id(p))
    return norm_param_ids, emb_param_ids


def partition_parameters_for_adamw(model: nn.Module) -> Dict[str, List[nn.Parameter]]:
    """Split trainable parameters into AdamW weight-decay and no-decay groups."""
    norm_param_ids, _ = _collect_special_param_ids(model)

    decay_params: List[nn.Parameter] = []
    no_decay_params: List[nn.Parameter] = []

    seen_ids = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))

        is_bias = name.endswith(".bias") or param.ndim < 2
        is_norm = id(param) in norm_param_ids

        if is_bias or is_norm:
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    return {
        "decay": decay_params,
        "no_decay": no_decay_params,
    }


def partition_parameters_for_muonp(
    model: nn.Module,
    non_muon_module_names: Tuple[str, ...] = _DEFAULT_NON_MUON_MODULE_NAMES,
    muon_decoder: bool = True,
) -> Dict[str, List[nn.Parameter]]:
    """Split trainable parameters into MuonP (2D hidden matrices), AdamW decay, and AdamW no-decay."""
    norm_param_ids, emb_param_ids = _collect_special_param_ids(model)
    non_muon_set = set(non_muon_module_names)

    muon_params: List[nn.Parameter] = []
    adamw_decay: List[nn.Parameter] = []
    adamw_no_decay: List[nn.Parameter] = []

    seen_ids = set()
    for name, param in model.named_parameters():
        if not param.requires_grad or id(param) in seen_ids:
            continue
        seen_ids.add(id(param))

        pid = id(param)
        is_bias = name.endswith(".bias") or param.ndim < 2
        is_norm = pid in norm_param_ids
        if is_bias or is_norm:
            adamw_no_decay.append(param)
            continue

        is_embedding = pid in emb_param_ids
        parts = name.split(".")
        is_non_muon_module = any(part in non_muon_set for part in parts)
        in_excluded_decoder = (not muon_decoder) and (parts[0] == "decoder")
        if param.ndim == 2 and not is_embedding and not is_non_muon_module and not in_excluded_decoder:
            muon_params.append(param)
        else:
            adamw_decay.append(param)

    return {
        "muon": muon_params,
        "adamw_decay": adamw_decay,
        "adamw_no_decay": adamw_no_decay,
    }


def _muon_lr_scale(shape: torch.Size, adjust_lr_fn: str) -> float:
    out_dim, in_dim = shape[-2], shape[-1]
    if adjust_lr_fn == "match_rms_adamw":
        return 0.2 * math.sqrt(max(out_dim, in_dim))
    if adjust_lr_fn == "original":
        return math.sqrt(max(1.0, out_dim / max(1, in_dim)))
    if adjust_lr_fn == "none":
        return 1.0
    raise ValueError(
        f"Unsupported adjust_lr_fn={adjust_lr_fn!r}; expected 'match_rms_adamw', 'original', or 'none'."
    )


class MuonP(Optimizer):
    """Hybrid MuonP (PolarExpress orthogonalized momentum) + decoupled AdamW optimizer.

    Parameter groups with `use_muon=True` apply Nesterov/heavy-ball momentum followed by
    PolarExpress orthogonalization (`NoahAmsel/PolarExpress`) and matrix aspect-ratio/RMS scaling.
    Parameter groups with `use_muon=False` (1D norms/biases, embeddings, conv3D, heads)
    use standard decoupled AdamW updates.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 5e-4,
        weight_decay: float = 0.01,
        momentum: float = 0.95,
        nesterov: bool = True,
        polar_express_steps: int = 5,
        adjust_lr_fn: str = "match_rms_adamw",
        betas: Tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ) -> None:
        if lr < 0.0:
            raise ValueError(f"Invalid learning rate: {lr}")
        if weight_decay < 0.0:
            raise ValueError(f"Invalid weight_decay value: {weight_decay}")
        if not 0.0 <= momentum < 1.0:
            raise ValueError(f"Invalid momentum value: {momentum}")
        if polar_express_steps < 1:
            raise ValueError(f"Invalid polar_express_steps: {polar_express_steps}")
        if adjust_lr_fn not in ("match_rms_adamw", "original", "none"):
            raise ValueError(
                f"Invalid adjust_lr_fn={adjust_lr_fn!r}; expected 'match_rms_adamw', 'original', or 'none'."
            )
        if not 0.0 <= betas[0] < 1.0 or not 0.0 <= betas[1] < 1.0:
            raise ValueError(f"Invalid betas: {betas}")
        if eps < 0.0:
            raise ValueError(f"Invalid eps: {eps}")

        defaults = dict(
            lr=lr,
            weight_decay=weight_decay,
            momentum=momentum,
            nesterov=nesterov,
            polar_express_steps=polar_express_steps,
            adjust_lr_fn=adjust_lr_fn,
            betas=betas,
            eps=eps,
            use_muon=True,
        )
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Optional[Callable[[], float]] = None) -> Optional[float]:
        loss: Optional[float] = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            use_muon = bool(group.get("use_muon", True))

            if use_muon:
                momentum = float(group["momentum"])
                nesterov = bool(group["nesterov"])
                pe_steps = int(group["polar_express_steps"])
                adjust_lr_fn = str(group["adjust_lr_fn"])

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    if grad.is_sparse:
                        raise RuntimeError("MuonP does not support sparse gradients")

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)

                    state = self.state[p]
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = torch.zeros_like(grad)
                        state["momentum_buffer"] = buf

                    buf.lerp_(grad, 1.0 - momentum)
                    update = grad.lerp(buf, momentum) if nesterov else buf
                    orth = polar_express(update, steps=pe_steps)
                    scale = _muon_lr_scale(p.shape, adjust_lr_fn)
                    p.add_(orth.to(dtype=p.dtype), alpha=-lr * scale)
            else:
                beta1, beta2 = group["betas"]
                eps = float(group["eps"])

                for p in group["params"]:
                    if p.grad is None:
                        continue
                    grad = p.grad
                    if grad.is_sparse:
                        raise RuntimeError("MuonP AdamW fallback does not support sparse gradients")

                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)

                    state = self.state[p]
                    if len(state) == 0:
                        state["step"] = 0
                        state["exp_avg"] = torch.zeros_like(p)
                        state["exp_avg_sq"] = torch.zeros_like(p)

                    state["step"] += 1
                    step_t = state["step"]
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)

                    bias_correction1 = 1.0 - beta1**step_t
                    bias_correction2 = 1.0 - beta2**step_t
                    step_size = lr / bias_correction1
                    denom = (exp_avg_sq.sqrt() / math.sqrt(bias_correction2)).add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def build_muonp_or_adamw_param_groups(
    module: nn.Module,
    *,
    optimizer_type: str = "muonp",
    lr: float,
    weight_decay: float,
    muon_lr: Optional[float] = None,
    muon_weight_decay: Optional[float] = None,
    muon_momentum: float = 0.95,
    muon_nesterov: bool = True,
    muon_polar_express_steps: int = 5,
    muon_adjust_lr: str = "match_rms_adamw",
    muon_decoder: bool = True,
    adamw_betas: Tuple[float, float] = (0.9, 0.95),
    adamw_eps: float = 1e-8,
) -> List[Dict[str, Any]]:
    """Build parameter groups for a module under `muonp` or `adamw`."""
    opt_key = optimizer_type.lower()
    if opt_key == "adamw":
        groups = partition_parameters_for_adamw(module)
        param_groups: List[Dict[str, Any]] = []
        if groups["decay"]:
            param_groups.append({"params": groups["decay"], "lr": lr, "weight_decay": weight_decay})
        if groups["no_decay"]:
            param_groups.append({"params": groups["no_decay"], "lr": lr, "weight_decay": 0.0})
        return param_groups

    if opt_key != "muonp":
        raise ValueError(f"Unsupported optimizer={optimizer_type!r}; expected 'muonp' or 'adamw'.")

    groups = partition_parameters_for_muonp(module, muon_decoder=muon_decoder)
    eff_muon_lr = lr if muon_lr is None else muon_lr
    eff_muon_wd = weight_decay if muon_weight_decay is None else muon_weight_decay
    param_groups = []
    if groups["muon"]:
        param_groups.append(
            {
                "params": groups["muon"],
                "use_muon": True,
                "lr": eff_muon_lr,
                "weight_decay": eff_muon_wd,
                "momentum": muon_momentum,
                "nesterov": muon_nesterov,
                "polar_express_steps": muon_polar_express_steps,
                "adjust_lr_fn": muon_adjust_lr,
            }
        )
    if groups["adamw_decay"]:
        param_groups.append(
            {
                "params": groups["adamw_decay"],
                "use_muon": False,
                "lr": lr,
                "weight_decay": weight_decay,
                "betas": adamw_betas,
                "eps": adamw_eps,
            }
        )
    if groups["adamw_no_decay"]:
        param_groups.append(
            {
                "params": groups["adamw_no_decay"],
                "use_muon": False,
                "lr": lr,
                "weight_decay": 0.0,
                "betas": adamw_betas,
                "eps": adamw_eps,
            }
        )
    return param_groups


def build_optimizer(
    model: nn.Module,
    *,
    optimizer_type: str = "muonp",
    lr: float = 5e-4,
    weight_decay: float = 0.01,
    adamw_betas: Tuple[float, float] = (0.9, 0.95),
    adamw_eps: float = 1e-8,
    muon_lr: Optional[float] = None,
    muon_momentum: float = 0.95,
    muon_nesterov: bool = True,
    muon_polar_express_steps: int = 5,
    muon_adjust_lr: str = "match_rms_adamw",
    muon_weight_decay: Optional[float] = None,
    muon_decoder: bool = True,
) -> Union[MuonP, AdamW]:
    """Instantiate a `MuonP` or `AdamW` optimizer for `model`."""
    opt_key = optimizer_type.lower()
    param_groups = build_muonp_or_adamw_param_groups(
        model,
        optimizer_type=opt_key,
        lr=lr,
        weight_decay=weight_decay,
        muon_lr=muon_lr,
        muon_weight_decay=muon_weight_decay,
        muon_momentum=muon_momentum,
        muon_nesterov=muon_nesterov,
        muon_polar_express_steps=muon_polar_express_steps,
        muon_adjust_lr=muon_adjust_lr,
        muon_decoder=muon_decoder,
        adamw_betas=adamw_betas,
        adamw_eps=adamw_eps,
    )
    if opt_key == "adamw":
        return AdamW(param_groups, lr=lr, betas=adamw_betas, eps=adamw_eps)
    return MuonP(
        param_groups,
        lr=lr,
        weight_decay=weight_decay,
        momentum=muon_momentum,
        nesterov=muon_nesterov,
        polar_express_steps=muon_polar_express_steps,
        adjust_lr_fn=muon_adjust_lr,
        betas=adamw_betas,
        eps=adamw_eps,
    )


def build_optimizer_and_scheduler(
    model: nn.Module,
    initial_lr: float = 5e-5,
    max_lr: float = 5e-4,
    final_lr: float = 1.5e-7,
    warmup_steps: int = 177_000,
    anneal_steps: int = 1_710_000,
    weight_decay: float = 0.01,
    adamw_betas: Tuple[float, float] = (0.9, 0.95),
    adamw_eps: float = 1e-8,
    anneal_strategy: str = "linear",
    warmup_strategy: str = "onecycle",
    optimizer_type: str = "muonp",
    muon_lr: Optional[float] = None,
    muon_momentum: float = 0.95,
    muon_nesterov: bool = True,
    muon_polar_express_steps: int = 5,
    muon_adjust_lr: str = "match_rms_adamw",
    muon_weight_decay: Optional[float] = None,
    muon_decoder: bool = True,
) -> Tuple[Union[MuonP, AdamW], Union[OneCycleLR, LambdaLR]]:
    """Create an optimizer (`MuonP` or `AdamW`) and LR scheduler."""
    opt_key = optimizer_type.lower()
    optimizer = build_optimizer(
        model,
        optimizer_type=opt_key,
        lr=max_lr,
        weight_decay=weight_decay,
        adamw_betas=adamw_betas,
        adamw_eps=adamw_eps,
        muon_lr=muon_lr,
        muon_momentum=muon_momentum,
        muon_nesterov=muon_nesterov,
        muon_polar_express_steps=muon_polar_express_steps,
        muon_adjust_lr=muon_adjust_lr,
        muon_weight_decay=muon_weight_decay,
        muon_decoder=muon_decoder,
    )

    if warmup_strategy == "linear":
        warmup_n = max(1, int(warmup_steps))
        anneal_n = max(1, int(anneal_steps))
        peak = max(max_lr, 1e-12)
        init_ratio = min(1.0, max(0.0, initial_lr) / peak)
        final_ratio = min(1.0, max(0.0, final_lr) / peak)

        def _lr_lambda(step: int) -> float:
            if step < warmup_n:
                progress = step / warmup_n
                return init_ratio + progress * (1.0 - init_ratio)
            progress = min(1.0, (step - warmup_n) / anneal_n)
            if anneal_strategy == "cos":
                return final_ratio + 0.5 * (1.0 - final_ratio) * (1.0 + math.cos(math.pi * progress))
            return 1.0 - progress * (1.0 - final_ratio)

        return optimizer, LambdaLR(optimizer, lr_lambda=_lr_lambda)

    if warmup_strategy != "onecycle":
        raise ValueError(f"Unsupported warmup_strategy={warmup_strategy!r}; expected 'linear' or 'onecycle'.")

    total_steps = max(3, warmup_steps + anneal_steps)
    pct_start = warmup_steps / total_steps
    min_pct = min(0.5, 1.5 / total_steps)
    pct_start = min(max(pct_start, min_pct), 0.95)
    div_factor = max_lr / initial_lr
    final_div_factor = initial_lr / final_lr

    max_lrs = [float(g["lr"]) for g in optimizer.param_groups]
    use_cycle_momentum = opt_key == "adamw"

    scheduler = OneCycleLR(
        optimizer,
        max_lr=max_lrs if len(max_lrs) > 1 else max_lr,
        total_steps=total_steps,
        pct_start=pct_start,
        anneal_strategy=anneal_strategy,
        cycle_momentum=use_cycle_momentum,
        base_momentum=0.85,
        max_momentum=adamw_betas[0],
        div_factor=div_factor,
        final_div_factor=final_div_factor,
    )

    return optimizer, scheduler


def build_plateau_linear_scheduler(
    optimizer: Optimizer,
    initial_lr: float,
    final_lr: float,
    total_steps: int,
    plateau_fraction: float = 0.0,
) -> LambdaLR:
    """Linear annealing schedule with optional initial plateau (used in Stages 2 and 3)."""
    total_steps = max(1, total_steps)
    plateau_steps = int(round(total_steps * plateau_fraction))
    decay_steps = max(1, total_steps - plateau_steps)
    min_ratio = final_lr / max(initial_lr, 1e-12)

    def _lr_lambda(step: int) -> float:
        if step < plateau_steps:
            return 1.0
        progress = min(1.0, (step - plateau_steps) / decay_steps)
        return 1.0 - progress * (1.0 - min_ratio)

    return LambdaLR(optimizer, lr_lambda=_lr_lambda)

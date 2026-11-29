"""FP32 models and consolidation for DeltaMamba-EHR.

Requires PyTorch 2.1+. No CUDA extensions are required. Pass arrays returned
by build_datasets.Cohort.batch to TemporalBatch.from_numpy. One process can
use a single visible device, with device='cuda:0' after GPU isolation.

Training configuration (effective batch size, early stopping, epochs, and
VAL-only lambda calibration) belongs to the training runner.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F


TIMINGS = ("vanilla", "time_embedding", "direct_dt", "decoupled")
PROJECTIONS = ("theta", "w_b", "w_c", "w_q", "w_o")
SELECTIVE_PROJECTIONS = frozenset(("theta", "w_b", "w_c", "w_q"))
RATE_MIN = math.log(2.0) / 96.0
RATE_MAX = math.log(2.0) / 0.5
MAX_LANDMARK_H = 48.0


def configure_strict_fp32() -> None:
    """Use IEEE FP32 matmuls on PyTorch versions with either precision API."""
    if hasattr(torch.backends.cuda.matmul, "fp32_precision"):
        torch.backends.fp32_precision = "ieee"
        torch.backends.cuda.matmul.fp32_precision = "ieee"
        torch.backends.cudnn.fp32_precision = "ieee"
        if hasattr(torch.backends, "mkldnn") and hasattr(torch.backends.mkldnn, "fp32_precision"):
            torch.backends.mkldnn.fp32_precision = "ieee"
    else:
        torch.set_float32_matmul_precision("highest")
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


@dataclass(frozen=True)
class TemporalBatch:
    """Ragged event records padded on the right. Query time is separate."""

    values: Tensor           # [B, T, J], standardized and zero-filled
    observed: Tensor         # [B, T, J], bool
    times_h: Tensor          # [B, T], hours from ICU admission
    valid: Tensor            # [B, T], bool
    static: Tensor           # [B, 2], standardized age and original sex code
    static_observed: Tensor  # [B, 2], bool
    landmark_h: Tensor       # [B]

    @classmethod
    def from_numpy(cls, arrays: Mapping, device: torch.device | str = "cpu") -> TemporalBatch:
        flags = {"observed", "valid", "static_observed"}
        return cls(**{
            name: torch.as_tensor(arrays[name], dtype=torch.bool if name in flags else torch.float32,
                                  device=device)
            for name in cls.__dataclass_fields__
        })

    @property
    def size(self) -> int:
        return self.values.size(0)

    def validate(self, channels: int, *, check_values: bool = False) -> None:
        if self.values.ndim != 3 or not self.size or self.values.size(-1) != channels:
            raise ValueError(f"Expected event values shaped [nonempty B, T, {channels}]")
        batch, steps, _ = self.values.shape
        specs = (
            (self.values, (batch, steps, channels), torch.float32),
            (self.observed, (batch, steps, channels), torch.bool),
            (self.times_h, (batch, steps), torch.float32),
            (self.valid, (batch, steps), torch.bool),
            (self.static, (batch, 2), torch.float32),
            (self.static_observed, (batch, 2), torch.bool),
            (self.landmark_h, (batch,), torch.float32),
        )
        if any(x.shape != shape or x.dtype != dtype or x.device != self.values.device
               for x, shape, dtype in specs):
            raise ValueError("Invalid batch shape, dtype, or device. Continuous tensors must be FP32.")
        if not check_values:
            return
        observed = self.observed & self.valid.unsqueeze(-1)
        order_error = (self.times_h[:, 1:] < self.times_h[:, :-1]) & self.valid[:, 1:]
        if (
            not torch.isfinite(self.landmark_h).all()
            or torch.any((self.landmark_h <= 0) | (self.landmark_h > MAX_LANDMARK_H))
            or torch.any(self.valid[:, 1:] & ~self.valid[:, :-1])
            or torch.any(order_error)
            or not torch.isfinite(self.times_h[self.valid]).all()
            or torch.any(self.valid & ((self.times_h < 0) | (self.times_h > self.landmark_h[:, None])))
            or not torch.isfinite(self.values[observed]).all()
            or not torch.isfinite(self.static[self.static_observed]).all()
        ):
            raise ValueError("Invalid landmark, event times, right padding, or observed values")


def _safe_times(batch: TemporalBatch) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
    # Cropping is repeated here to keep inference causal if passed later observations.
    active = batch.valid & (batch.times_h >= 0.0) & (batch.times_h <= batch.landmark_h[:, None])
    safe = batch.times_h.masked_fill(~active, 0.0)
    start = safe.new_zeros((batch.size, 1))
    through = torch.cat((start, safe), dim=1)
    gaps = (through[:, 1:] - through[:, :-1]).clamp_min(0.0)
    gaps = torch.minimum(gaps, batch.landmark_h[:, None]).masked_fill(~active, 0.0)
    last_event = through.amax(dim=1)
    tail = torch.minimum((batch.landmark_h - last_event).clamp_min(0.0), batch.landmark_h)
    observed = batch.observed & active.unsqueeze(-1)
    return safe, gaps, tail, observed, active


def _landmark_recency(batch: TemporalBatch, times: Tensor, observed: Tensor) -> tuple[Tensor, Tensor]:
    recorded_times = torch.where(observed, times.unsqueeze(-1), -1.0)
    sentinel = times.new_full((batch.size, 1, observed.size(-1)), -1.0)
    last = torch.cat((sentinel, recorded_times), dim=1).amax(dim=1)
    never = last < 0.0
    gaps = (batch.landmark_h[:, None] - last.clamp_min(0.0)).clamp_min(0.0)
    return gaps, never


def _head_inputs(
    temporal: Tensor, batch: TemporalBatch, landmark_gap: Tensor, never: Tensor,
    *, time_aware: bool,
) -> Tensor:
    static = batch.static.masked_fill(~batch.static_observed, 0.0)
    recency = torch.log1p(landmark_gap) if time_aware else torch.zeros_like(landmark_gap)
    return torch.cat((temporal, static, batch.static_observed.to(torch.float32),
                      recency, never.to(torch.float32)), dim=-1)


def _paired_affines(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    paired = 2 * (a.size(1) // 2)
    earlier_a, later_a = a[:, :paired:2], a[:, 1:paired:2]
    earlier_b, later_b = b[:, :paired:2], b[:, 1:paired:2]
    return later_a * earlier_a, later_b + later_a * earlier_b


def _prefix_affines(a: Tensor, b: Tensor) -> tuple[Tensor, Tensor]:
    steps = a.size(1)
    if steps <= 1:
        return a, b
    pair_a, pair_b = _prefix_affines(*_paired_affines(a, b))
    n_after_first = (steps - 1) // 2
    even_a = torch.cat((a[:, :1], a[:, 2::2] * pair_a[:, :n_after_first]), dim=1)
    even_b = torch.cat((b[:, :1], b[:, 2::2] + a[:, 2::2] * pair_b[:, :n_after_first]), dim=1)
    n_pairs = steps // 2
    prefix_a = torch.stack((even_a[:, :n_pairs], pair_a), dim=2).flatten(1, 2)
    prefix_b = torch.stack((even_b[:, :n_pairs], pair_b), dim=2).flatten(1, 2)
    return (torch.cat((prefix_a, even_a[:, n_pairs:]), dim=1),
            torch.cat((prefix_b, even_b[:, n_pairs:]), dim=1))


def affine_scan(
    decay: Tensor, write: Tensor, initial: Tensor | None = None, *, last_only: bool = False,
) -> Tensor:
    """Inclusive affine scan of h[i] = decay[i] * h[i-1] + write[i].

    Input layout is [B, T, ...state_shape]. The tree uses linear arithmetic
    work and logarithmic dependency depth. 'Exact' refers to the recurrence,
    with normal FP32 round-off and a different summation order from a loop.
    Padding uses (1, 0). With last_only, only the terminal state is produced.
    """
    if (decay.ndim < 2 or decay.shape != write.shape or decay.dtype != torch.float32
            or write.dtype != torch.float32 or decay.device != write.device):
        raise ValueError("Affine operands must be identically shaped FP32 tensors")
    initial_shape = (decay.size(0), *decay.shape[2:])
    if initial is not None and (initial.shape != initial_shape or initial.dtype != torch.float32
                                or initial.device != decay.device):
        raise ValueError("Initial state shape, dtype, or device does not match the scan")
    if not decay.size(1):
        if not last_only:
            return write
        return initial if initial is not None else write.new_zeros(initial_shape)

    a, b = decay, write
    if last_only:
        while a.size(1) > 1:
            odd_length = a.size(1) % 2
            tail_a, tail_b = a[:, -1:], b[:, -1:]
            a, b = _paired_affines(a, b)
            if odd_length:
                a, b = torch.cat((a, tail_a), dim=1), torch.cat((b, tail_b), dim=1)
        return b[:, 0] if initial is None else a[:, 0] * initial + b[:, 0]

    a, b = _prefix_affines(a, b)
    return b if initial is None else a * initial.unsqueeze(1) + b


def _readout_head(input_dim: int) -> nn.Sequential:
    dtype = torch.float32
    return nn.Sequential(
        nn.Linear(input_dim, 64, dtype=dtype),
        nn.LayerNorm(64, dtype=dtype),
        nn.GELU(),
        nn.Dropout(0.1),
        nn.Linear(64, 1, dtype=dtype),
    )


class SharedAdapterBank(nn.Module):
    """One rank-four bank. Effective tensors are recomputed for every forward."""

    def __init__(self, channels: int, states: int = 8):
        super().__init__()
        if channels < 4 or states < 4:
            raise ValueError("Rank-four adapters require at least four channels and state features")
        self.rank = 4
        shapes = {
            "theta": (channels, states),
            "w_b": (states, channels),
            "w_c": (states, channels),
            "w_q": (channels, channels),
            "w_o": (channels, channels),
        }
        self.base = nn.ParameterDict()
        self.left = nn.ParameterDict()
        self.right = nn.ParameterDict()
        for name, (rows, cols) in shapes.items():
            weight = torch.empty(rows, cols, dtype=torch.float32)
            nn.init.kaiming_uniform_(weight, a=math.sqrt(5))
            self.base[name] = nn.Parameter(weight)
            self.left[name] = nn.Parameter(torch.zeros(rows, self.rank, dtype=torch.float32))
            right = torch.empty(cols, self.rank, dtype=torch.float32)
            nn.init.uniform_(right, -1.0 / math.sqrt(cols), 1.0 / math.sqrt(cols))
            self.right[name] = nn.Parameter(right)
        with torch.no_grad():
            half_life = torch.logspace(0.0, math.log10(48.0), states, dtype=torch.float32)
            rates = math.log(2.0) / half_life
            theta = torch.logit((rates - RATE_MIN) / (RATE_MAX - RATE_MIN))
            self.base["theta"].copy_(theta.expand(channels, -1))
            nn.init.normal_(self.base["w_q"], mean=0.0, std=0.02 / math.sqrt(channels))

    def effective(self, adapted: bool) -> dict[str, Tensor]:
        if not adapted:
            return {name: self.base[name] for name in PROJECTIONS}
        return {name: self.base[name] + self.left[name] @ self.right[name].T
                for name in PROJECTIONS}


@dataclass(frozen=True)
class LandmarkOutput:
    logits: Tensor
    prior_state: Tensor
    landmark_state: Tensor
    read_components: Tensor
    temporal_embedding: Tensor
    tail_h: Tensor


class DeltaMamba(nn.Module):
    """One causal S6 layer. No convolution and no bypass at the landmark.

    Its read-only query uses fixed learned content for C and the output gate.
    The state and its elementwise weighted read components contract with the
    query gap for 'decoupled'. A signed projection, static/recency covariates,
    and the nonlinear classifier can produce non-monotone risk probabilities.
    """

    def __init__(self, n_variables: int, timing: str = "decoupled", n_states: int = 8):
        super().__init__()
        if n_variables < 2 or timing not in TIMINGS:
            raise ValueError(f"Use at least two variables and one of {TIMINGS}")
        configure_strict_fp32()
        self.n_variables = n_variables
        self.width = 2 * n_variables
        self.n_states = n_states
        self.timing = timing
        d = self.width
        dtype = torch.float32
        self.in_projection = nn.Linear(2 * n_variables + 1, d, dtype=dtype)
        self.input_norm = nn.LayerNorm(d, dtype=dtype)
        self.bank = SharedAdapterBank(d, n_states)
        self.q_bias = nn.Parameter(torch.full((d,), math.log(math.expm1(0.25)), dtype=dtype))
        self.query = nn.Parameter(torch.empty(d, dtype=dtype))
        nn.init.normal_(self.query, std=1.0 / math.sqrt(d))
        self.query_gate = nn.Linear(d, d, dtype=dtype)
        self.head = _readout_head(d + 4 + 2 * n_variables)
        self.set_update_mode("full")

    def set_update_mode(self, mode: Literal["full", "adapter"]) -> None:
        """Full uses only base weights. Adapter trains the shared bank and head."""
        if mode not in ("full", "adapter"):
            raise ValueError(f"Unknown update mode {mode}")
        self.update_mode = mode
        for name, param in self.named_parameters():
            adapter = name.startswith(("bank.left.", "bank.right."))
            head = name.startswith("head.")
            param.requires_grad_(head or (adapter if mode == "adapter" else not adapter))

    def get_extra_state(self) -> dict[str, str]:
        return {"update_mode": self.update_mode, "timing": self.timing}

    def set_extra_state(self, state: dict[str, str]) -> None:
        if state["timing"] != self.timing:
            raise ValueError("Checkpoint timing does not match model timing")
        self.set_update_mode(state["update_mode"])

    def effective_projections(self) -> dict[str, Tensor]:
        with torch.autocast(self.query.device.type, enabled=False):
            if any(p.dtype != torch.float32 for p in self.parameters()):
                raise TypeError("DeltaMamba parameters must remain FP32")
            return self.bank.effective(self.update_mode == "adapter")

    def readout_parameters(self) -> dict[str, Tensor]:
        return {f"head.{name}": parameter for name, parameter in self.head.named_parameters()}

    @staticmethod
    def rates(theta: Tensor) -> Tensor:
        return RATE_MIN + (RATE_MAX - RATE_MIN) * torch.sigmoid(theta)

    def decay_curves(self, gaps_h: Tensor, theta: Tensor | None = None) -> Tensor:
        if gaps_h.dtype != torch.float32 or gaps_h.ndim != 1:
            raise ValueError("Expected an FP32 vector of gaps in hours")
        theta = self.effective_projections()["theta"] if theta is None else theta
        if theta.dtype != torch.float32 or theta.device != gaps_h.device:
            raise ValueError("Decay grid and theta must be FP32 tensors on the same device")
        with torch.autocast(gaps_h.device.type, enabled=False):
            return torch.exp(-gaps_h.clamp(0.0, MAX_LANDMARK_H)[:, None, None] * self.rates(theta))

    def _steps(self, q: Tensor, gap: Tensor) -> tuple[Tensor, Tensor]:
        if self.timing == "decoupled":
            return gap.unsqueeze(-1), q
        if self.timing == "direct_dt":
            q = q * (1.0 + torch.log1p(gap)).unsqueeze(-1)
        return q, q

    def forward(
        self, batch: TemporalBatch, *, effective: Mapping[str, Tensor] | None = None,
        theta_override: Tensor | None = None, return_details: bool = False,
    ) -> Tensor | LandmarkOutput:
        batch.validate(self.n_variables)
        with torch.autocast(batch.values.device.type, enabled=False):
            weights = self.effective_projections() if effective is None else effective
            theta = weights["theta"] if theta_override is None else theta_override
            if theta.shape != weights["theta"].shape or theta.dtype != torch.float32 or theta.device != batch.values.device:
                raise ValueError("Theta override must match the receiving FP32 SSM")
            times, gaps, tail, observed, active = _safe_times(batch)
            clock = torch.log1p(gaps) if self.timing == "time_embedding" else torch.zeros_like(gaps)
            values = batch.values.masked_fill(~observed, 0.0)
            inputs = torch.cat((values, observed.to(torch.float32), clock.unsqueeze(-1)), dim=-1)
            x = F.silu(self.input_norm(self.in_projection(inputs)))
            b = F.linear(x, weights["w_b"])
            q = F.softplus(F.linear(x, weights["w_q"], self.q_bias)).clamp(1e-3, 1.0)
            retention_step, write_scale = self._steps(q, gaps)
            rates = self.rates(theta)
            retention_step = retention_step.masked_fill(~active[:, :, None], 0.0)
            log_retention = -retention_step.unsqueeze(-1) * rates
            channel_mask = observed.repeat_interleave(2, dim=-1)
            write = (x * write_scale).masked_fill(~channel_mask, 0.0).unsqueeze(-1) * b.unsqueeze(-2)
            prior = affine_scan(torch.exp(log_retention), write, last_only=True)

            # This is an explicit zero-write query. It has no D*x or residual path.
            q_at_query = F.softplus(F.linear(self.query, weights["w_q"], self.q_bias)).clamp(1e-3, 1.0)
            query_step, _ = self._steps(q_at_query, tail)
            query_state = prior * torch.exp(-query_step.unsqueeze(-1) * rates)
            c_at_query = F.linear(self.query, weights["w_c"])
            gate_at_query = F.silu(self.query_gate(self.query))
            read_components = query_state * c_at_query * gate_at_query.unsqueeze(-1)
            temporal = F.linear(read_components.sum(dim=-1), weights["w_o"])
            landmark_gap, never = _landmark_recency(batch, times, observed)
            logits = self.head(_head_inputs(temporal, batch, landmark_gap, never,
                                           time_aware=self.timing != "vanilla")).squeeze(-1)
            if return_details:
                return LandmarkOutput(logits, prior, query_state, read_components, temporal, tail)
            return logits


class GRUD(nn.Module):
    """GRU-D with train-mean input decay and a decay-only landmark query."""

    def __init__(self, n_variables: int, train_feature_mean: Tensor, hidden_size: int = 64):
        super().__init__()
        if n_variables < 1 or hidden_size < 1 or train_feature_mean.shape != (n_variables,):
            raise ValueError("Train mean must have one entry per dynamic feature")
        configure_strict_fp32()
        self.n_variables = n_variables
        self.hidden_size = hidden_size
        dtype = torch.float32
        mean = train_feature_mean.detach().to(dtype=dtype, device="cpu").clone()
        if not torch.isfinite(mean).all():
            raise ValueError("GRU-D feature means must be finite")
        self.register_buffer("feature_mean", mean)
        self.input_decay_w = nn.Parameter(torch.full((n_variables,), 0.1, dtype=dtype))
        self.input_decay_b = nn.Parameter(torch.zeros(n_variables, dtype=dtype))
        self.hidden_decay = nn.Linear(n_variables, hidden_size, dtype=dtype)
        nn.init.constant_(self.hidden_decay.weight, 0.1 / n_variables)
        nn.init.zeros_(self.hidden_decay.bias)
        self.in_gates = nn.Linear(2 * n_variables, 3 * hidden_size, dtype=dtype)
        self.h_gates = nn.Linear(hidden_size, 2 * hidden_size, bias=False, dtype=dtype)
        self.h_candidate = nn.Linear(hidden_size, hidden_size, bias=False, dtype=dtype)
        self.head = _readout_head(hidden_size + 4 + 2 * n_variables)

    def forward(self, batch: TemporalBatch) -> Tensor:
        batch.validate(self.n_variables)
        if self.feature_mean.dtype != torch.float32 or any(p.dtype != torch.float32 for p in self.parameters()):
            raise TypeError("GRU-D parameters and buffers must remain FP32")
        with torch.autocast(batch.values.device.type, enabled=False):
            times, _, tail, observed, active = _safe_times(batch)
            recorded = torch.where(observed, times.unsqueeze(-1), -1.0)
            sentinel = times.new_full((batch.size, 1, self.n_variables), -1.0)
            last_seen = torch.cat((sentinel, recorded), dim=1).cummax(dim=1).values[:, :-1]
            delta = (times.unsqueeze(-1) - last_seen.clamp_min(0.0)).clamp_min(0.0)
            values = batch.values.masked_fill(~observed, 0.0)
            mu = self.feature_mean.unsqueeze(0)
            previous_value = mu.expand(batch.size, -1)
            state = values.new_zeros((batch.size, self.hidden_size))
            decay_x = torch.exp(-F.relu(delta * self.input_decay_w + self.input_decay_b))
            decay_h = torch.exp(-F.relu(self.hidden_decay(delta)))
            for step in range(batch.values.size(1)):
                mask = observed[:, step]
                v = values[:, step]
                x = torch.where(mask, v, decay_x[:, step] * previous_value + (1 - decay_x[:, step]) * mu)
                decayed = state * decay_h[:, step]
                ix, iz, ic = self.in_gates(torch.cat((x, mask.to(torch.float32)), dim=-1)).chunk(3, dim=-1)
                hx, hz = self.h_gates(decayed).chunk(2, dim=-1)
                reset = torch.sigmoid(ix + hx)
                update = torch.sigmoid(iz + hz)
                candidate = torch.tanh(ic + self.h_candidate(reset * decayed))
                proposed = (1.0 - update) * decayed + update * candidate
                state = torch.where(active[:, step, None], proposed, state)
                previous_value = torch.where(mask, v, previous_value)
            # The last interval uses only incremental time since the last event.
            tail_input = tail.unsqueeze(-1).expand(-1, self.n_variables)
            temporal = state * torch.exp(-F.relu(self.hidden_decay(tail_input)))
            landmark_gap, never = _landmark_recency(batch, times, observed)
            return self.head(_head_inputs(temporal, batch, landmark_gap, never,
                                         time_aware=True)).squeeze(-1)


@dataclass(frozen=True)
class FisherEstimate:
    diagonal: dict[str, Tensor]
    anchor: dict[str, Tensor]
    sampled_indices: tuple[int, ...]


def exact_diagonal_fisher(
    model: DeltaMamba,
    current_train_indices: Sequence[int],
    make_batch: Callable[[list[int]], TemporalBatch],
    *,
    seed: int,
    sample_size: int = 256,
    microbatch: int = 4,
) -> FisherEstimate:
    """Mean exact Bernoulli model Fisher on a uniform sample without replacement.

    Switch to adapter mode before calling. Each standard-basis VJP is the
    gradient of one logit against the actual non-leaf effective projections
    used in that forward pass and all head parameters. A batch only groups
    those exact gradients, with dropout disabled and no RNG probes. Set
    microbatch=1 to use a plain VJP on devices with tight memory.
    """
    if model.update_mode != "adapter":
        raise ValueError("Fisher estimation requires adapter update mode")
    if torch.is_inference_mode_enabled():
        raise RuntimeError("Estimate Fisher outside torch.inference_mode")
    candidates = sorted(map(int, current_train_indices))
    if sample_size < 1 or microbatch < 1 or len(candidates) < sample_size:
        raise ValueError("Provide at least sample_size distinct current-domain training indices")
    if len(set(candidates)) != len(candidates) or candidates[0] < 0:
        raise ValueError("Fisher candidates must be distinct, nonnegative indices")
    rng = torch.Generator(device="cpu").manual_seed(seed)
    order = torch.randperm(len(candidates), generator=rng, device="cpu")[:sample_size].tolist()
    sampled = tuple(candidates[i] for i in order)
    projected = model.effective_projections()
    named = {**projected, **model.readout_parameters()}
    anchor = {name: value.detach().clone() for name, value in named.items()}
    diagonal = {name: torch.zeros_like(value) for name, value in anchor.items()}
    training = model.training
    model.eval()
    try:
        with torch.enable_grad(), torch.autocast(model.query.device.type, enabled=False):
            for start in range(0, sample_size, microbatch):
                indices = list(sampled[start:start + microbatch])
                batch = make_batch(indices)
                if len(indices) != batch.size:
                    raise ValueError("Fisher batch has a different number of records than requested")
                effective = model.effective_projections()
                if any(p.is_leaf or not p.requires_grad for p in effective.values()):
                    raise RuntimeError("Expected differentiable, non-leaf effective projections")
                coordinates = {**effective, **model.readout_parameters()}
                logits = model(batch, effective=effective)
                weight = torch.sigmoid(logits.detach()) * torch.sigmoid(-logits.detach())
                inputs = tuple(coordinates.values())
                if len(indices) == 1:
                    single = torch.autograd.grad(logits[0], inputs, allow_unused=True)
                    gradients = tuple(g.unsqueeze(0) if g is not None else None for g in single)
                else:
                    basis = torch.eye(len(indices), dtype=torch.float32, device=logits.device)
                    gradients = torch.autograd.grad(
                        logits, inputs, grad_outputs=basis, is_grads_batched=True, allow_unused=True,
                    )
                for name, grad in zip(coordinates, gradients):
                    if grad is not None:
                        shape = (len(indices),) + (1,) * (grad.ndim - 1)
                        diagonal[name].add_((grad.square() * weight.reshape(shape)).sum(dim=0))
    finally:
        model.train(training)
    for value in diagonal.values():
        value.div_(sample_size)
        if not torch.isfinite(value).all():
            raise FloatingPointError("Nonfinite diagonal Fisher")
    return FisherEstimate(diagonal, anchor, sampled)


@dataclass(frozen=True)
class ConsolidationState:
    diagonal: dict[str, Tensor]
    anchor: dict[str, Tensor]

    @property
    def persistent_bytes(self) -> int:
        return sum(value.numel() * value.element_size()
                   for collection in (self.diagonal, self.anchor) for value in collection.values())

    def penalty(self, model: DeltaMamba, lambda_cl: float) -> Tensor:
        """Trace-normalized Fisher penalty, including lambda / 2."""
        if model.update_mode != "adapter" or not math.isfinite(lambda_cl) or lambda_cl < 0:
            raise ValueError("Use adapter mode and a finite nonnegative lambda")
        with torch.autocast(model.query.device.type, enabled=False):
            current = {**model.effective_projections(), **model.readout_parameters()}
            scale = model.query.new_zeros(())
            cost = model.query.new_zeros(())
            for name, importance in self.diagonal.items():
                cost = cost + (importance * (current[name] - self.anchor[name]).square()).sum()
                scale = scale + importance.sum()
            return (lambda_cl / 2.0) * cost / (scale + 1e-12)


def update_consolidation(
    estimate: FisherEstimate, method: Literal["ewc", "sgfc"],
    prior: ConsolidationState | None = None, discount: float = 0.9,
) -> ConsolidationState:
    """Accumulate online Fisher and anchor to the selected current checkpoint."""
    if method not in ("ewc", "sgfc") or not 0.0 <= discount <= 1.0:
        raise ValueError("Invalid consolidation method or discount")
    keys = tuple(name for name in estimate.diagonal
                 if method == "ewc" or name in SELECTIVE_PROJECTIONS)
    if prior is not None and set(keys) != set(prior.diagonal):
        raise ValueError("Previous consolidation state targets a different parameter set")
    diagonal = {name: estimate.diagonal[name].clone() for name in keys}
    if prior is not None:
        for name in keys:
            diagonal[name].add_(prior.diagonal[name], alpha=discount)
    return ConsolidationState(diagonal, {name: estimate.anchor[name].clone() for name in keys})

"""AdaSmoothDelta по Jun Lu, arXiv:2205.00832v2, раздел 5.7."""

import math

import torch
from torch.optim import Optimizer


class AdaSmoothDelta(Optimizer):
    def __init__(self, params, lr=0.5, fast=0.5, slow=0.99, eps=1e-6):
        if not math.isfinite(lr) or lr <= 0 or not 0 <= fast < slow < 1:
            raise ValueError("Требуются lr > 0 и 0 <= fast < slow < 1")
        if not math.isfinite(eps) or eps <= 0:
            raise ValueError("Требуется eps > 0")
        super().__init__(params, {"lr": lr, "fast": fast, "slow": slow, "eps": eps})

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, fast, slow, eps = (group[key] for key in ("lr", "fast", "slow", "eps"))
            for parameter in group["params"]:
                grad = parameter.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("AdaSmoothDelta поддерживает плотные градиенты")
                state = self.state[parameter]
                if not state:
                    for key in ("grad2", "step2", "displacement", "distance"):
                        state[key] = torch.zeros_like(parameter)
                # ER близок к 1 при движении в одном направлении и к 0 при колебаниях.
                ratio = state["displacement"].abs().div_(state["distance"].clamp_min(1e-30)).clamp_(max=1)
                smoothing = ratio.mul_(slow - fast).add_(1 - slow).square_()
                state["grad2"].lerp_(grad.square(), smoothing)
                # Используем RMS уже известных шагов. eps в числителе даёт ненулевой старт.
                scale = ((state["step2"] + eps) / (state["grad2"] + eps)).sqrt_()
                delta = grad.mul(scale).mul_(-lr)
                state["step2"].lerp_(delta.square(), 1 - smoothing)
                parameter.add_(delta)
                state["displacement"].add_(delta)
                state["distance"].add_(delta.abs())
        return loss

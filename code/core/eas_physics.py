"""
eas_physics.py
Model fisika P1 untuk EAS SPS PINN 2026/2027.

Implementasi:
- chamber_response: model chamber orde satu dengan zero-order hold.
- MOXArray: model sensor MOX orde satu dengan kesetimbangan hukum pangkat.
- Integrasi sensor menggunakan Euler eksplisit sesuai persamaan pada PDF EAS.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
from torch import nn


def chamber_response(
    c_in: np.ndarray,
    dt: float = 1.0,
    tau_c: float = 12.0,
    td_s: float = 0.0,
) -> np.ndarray:
    """
    Respons chamber:
        tau_c * dc_ch/dt = c_in(t - td) - c_ch(t)
    Diskretisasi exact zero-order hold:
        c[n] = a*c[n-1] + (1-a)*c_in_delayed[n]
        a = exp(-dt/tau_c)

    td_s diperlakukan sebagai delay tetap (bukan parameter yang dilatih),
    karena daftar parameter P1 yang diminta dosen tidak memasukkan td.
    Delay pecahan detik ditangani dengan interpolasi linear.
    """
    u = np.asarray(c_in, dtype=np.float64).reshape(-1)
    if u.size == 0:
        raise ValueError("c_in tidak boleh kosong.")
    if dt <= 0 or tau_c <= 0 or td_s < 0:
        raise ValueError("dt dan tau_c harus positif; td_s tidak boleh negatif.")
    if not np.all(np.isfinite(u)):
        raise ValueError("c_in mengandung NaN atau inf.")

    u = np.maximum(u, 0.0)
    time = np.arange(u.size, dtype=np.float64) * float(dt)
    delayed = np.interp(time - float(td_s), time, u, left=float(u[0]), right=float(u[-1]))

    a = float(np.exp(-dt / tau_c))
    out = np.empty_like(delayed)
    out[0] = delayed[0]
    for n in range(1, delayed.size):
        out[n] = a * out[n - 1] + (1.0 - a) * delayed[n]
    return out.astype(np.float32)


@torch.jit.script
def _simulate_mox_batch(
    y0: torch.Tensor,
    c_x: torch.Tensor,
    c_e: torch.Tensor,
    g0: torch.Tensor,
    k_x: torch.Tensor,
    k_e: torch.Tensor,
    beta: torch.Tensor,
    tau_up: torch.Tensor,
    tau_down: torch.Tensor,
    dt: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Batched Euler integration.

    Shapes:
      y0: (batch, channels)
      c_x, c_e: (batch, time)
      physical parameters: (channels,)
    Returns:
      y_hat: (batch, channels, time)
      positivity_penalty: scalar
    """
    y = y0
    outputs = torch.jit.annotate(list[torch.Tensor], [])
    outputs.append(y)
    penalty = torch.zeros((), dtype=y.dtype, device=y.device)
    n_time = c_x.size(1)

    for n in range(n_time - 1):
        x_n = c_x[:, n].unsqueeze(1)
        e_n = c_e[:, n].unsqueeze(1)
        argument = 1.0 + k_x.unsqueeze(0) * x_n + k_e.unsqueeze(0) * e_n

        # Penalti menjaga argumen logaritma tetap positif.
        penalty = penalty + torch.relu(0.05 - argument).pow(2).mean()
        log_argument = torch.log(torch.clamp(argument, min=0.05))
        y_eq = g0.unsqueeze(0) + beta.unsqueeze(0) * log_argument

        tau_n = torch.where(y_eq >= y, tau_up.unsqueeze(0), tau_down.unsqueeze(0))
        y = y + (dt / tau_n) * (y_eq - y)
        outputs.append(y)

    return torch.stack(outputs, dim=2), penalty / max(1, n_time - 1)


class MOXArray(nn.Module):
    """
    Parameter model per kanal sensor:
      g0, kX, kE, beta, tau_up, tau_down.

    Konsentrasi dinormalisasi sebelum masuk ke model. kX dan kE di sini
    adalah koefisien terhadap konsentrasi ternormalisasi. Konversi ke
    satuan ppm^-1 dilakukan di eas_pinn.py.
    """

    def __init__(
        self,
        g0_init: np.ndarray,
        kx_init: np.ndarray,
        ke_init: np.ndarray,
        tau_up_init: np.ndarray | None = None,
        tau_down_init: np.ndarray | None = None,
        asymmetric_tau: bool = True,
        tau_min: float = 1.0,
        tau_max: float | None = None,
    ) -> None:
        super().__init__()
        g0 = np.asarray(g0_init, dtype=np.float32)
        kx = np.asarray(kx_init, dtype=np.float32)
        ke = np.asarray(ke_init, dtype=np.float32)
        if not (g0.ndim == kx.ndim == ke.ndim == 1 and g0.size == kx.size == ke.size):
            raise ValueError("g0_init, kx_init, dan ke_init harus berupa vektor dengan panjang sama.")

        self.n_channels = int(g0.size)
        self.asymmetric_tau = bool(asymmetric_tau)
        self.tau_min = float(tau_min)
        # tau_max dipertahankan hanya untuk kompatibilitas pemanggilan lama;
        # parameterisasi mengikuti tips PDF: tau = tau_min + exp(theta).
        self.tau_max = None if tau_max is None else float(tau_max)
        if self.tau_min <= 0:
            raise ValueError("tau_min harus positif.")

        kx = np.clip(kx, -4.8, 4.8)
        ke = np.clip(ke, -4.8, 4.8)
        self.g0 = nn.Parameter(torch.tensor(g0))
        self.raw_kx = nn.Parameter(torch.tensor(np.arctanh(kx / 5.0), dtype=torch.float32))
        self.raw_ke = nn.Parameter(torch.tensor(np.arctanh(ke / 5.0), dtype=torch.float32))

        beta_initial = np.full(self.n_channels, 1.0, dtype=np.float32)
        beta_raw = np.log(np.expm1(beta_initial)).astype(np.float32)
        self.raw_beta = nn.Parameter(torch.tensor(beta_raw, dtype=torch.float32))

        if tau_up_init is None:
            tau_up_init = np.full(self.n_channels, 10.0, dtype=np.float32)
        if tau_down_init is None:
            tau_down_init = np.full(self.n_channels, 20.0, dtype=np.float32)

        tau_up_init = np.maximum(np.asarray(tau_up_init, dtype=np.float32), tau_min + 0.1)
        tau_down_init = np.maximum(np.asarray(tau_down_init, dtype=np.float32), tau_min + 0.1)

        def inverse_tau(value: np.ndarray) -> np.ndarray:
            return np.log(np.maximum(value - tau_min, 1e-5)).astype(np.float32)

        self.raw_tau_up = nn.Parameter(torch.tensor(inverse_tau(tau_up_init)))
        self.raw_tau_down = nn.Parameter(torch.tensor(inverse_tau(tau_down_init)))

    def physical_parameters(self) -> dict[str, torch.Tensor]:
        k_x = 5.0 * torch.tanh(self.raw_kx)
        k_e = 5.0 * torch.tanh(self.raw_ke)
        beta = torch.nn.functional.softplus(self.raw_beta) + 1e-6
        tau_up = self.tau_min + torch.exp(self.raw_tau_up)
        if self.asymmetric_tau:
            tau_down = self.tau_min + torch.exp(self.raw_tau_down)
        else:
            tau_down = tau_up
        return {
            "g0": self.g0,
            "kX": k_x,
            "kE": k_e,
            "beta": beta,
            "tau_up": tau_up,
            "tau_down": tau_down,
        }

    def simulate_batch(
        self,
        y0: torch.Tensor,
        c_x: torch.Tensor,
        c_e: torch.Tensor,
        dt: float = 1.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        p = self.physical_parameters()
        return _simulate_mox_batch(
            y0, c_x, c_e,
            p["g0"], p["kX"], p["kE"], p["beta"],
            p["tau_up"], p["tau_down"], float(dt),
        )

    def simulate(
        self,
        y0: torch.Tensor,
        c_x: torch.Tensor,
        c_e: torch.Tensor,
        dt: float = 1.0,
    ) -> torch.Tensor:
        """Simulasikan satu jendela (time,) untuk seluruh kanal."""
        y0 = torch.as_tensor(y0, dtype=torch.float32)
        c_x = torch.as_tensor(c_x, dtype=torch.float32)
        c_e = torch.as_tensor(c_e, dtype=torch.float32)
        pred, _ = self.simulate_batch(y0.unsqueeze(0), c_x.unsqueeze(0), c_e.unsqueeze(0), dt)
        return pred[0].transpose(0, 1)


    def residual(
        self,
        c_x: torch.Tensor,
        c_e: torch.Tensor,
        y: torch.Tensor,
        y_dot: torch.Tensor,
        parameters: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """
        Residual ODE diskret untuk P2 sesuai Persamaan (5) pada modul EAS.

        Parameter
        ---------
        c_x, c_e:
            Estimasi konsentrasi chamber yang telah dinormalisasi ke [0, 1].
            Bentuk (N,) atau (N, 1).
        y:
            Log-konduktansi terukur, bentuk (N, n_channels).
        y_dot:
            Turunan Savitzky-Golay dari y, dengan satuan per detik.
        parameters:
            Opsional parameter fisika beku dari P1. Jika None, parameter
            model saat ini digunakan.

        Return
        ------
        Tensor residual dengan bentuk sama seperti y:
            r_i[n] = y_dot_i[n] - (y_eq_i(c_hat[n]) - y_i[n]) / tau_i(±)
        """
        p = parameters if parameters is not None else self.physical_parameters()
        y = torch.as_tensor(y, dtype=self.g0.dtype, device=self.g0.device)
        y_dot = torch.as_tensor(y_dot, dtype=y.dtype, device=y.device)
        c_x = torch.as_tensor(c_x, dtype=y.dtype, device=y.device).reshape(-1, 1)
        c_e = torch.as_tensor(c_e, dtype=y.dtype, device=y.device).reshape(-1, 1)

        if y.ndim == 1:
            y = y.unsqueeze(0)
        if y_dot.ndim == 1:
            y_dot = y_dot.unsqueeze(0)
        if y.shape != y_dot.shape:
            raise ValueError(f"y dan y_dot harus memiliki bentuk sama, ditemukan {y.shape} dan {y_dot.shape}.")
        if y.shape[1] != self.n_channels:
            raise ValueError(f"Jumlah kanal y ({y.shape[1]}) tidak cocok dengan model ({self.n_channels}).")
        if c_x.shape[0] != y.shape[0] or c_e.shape[0] != y.shape[0]:
            raise ValueError("Panjang c_x dan c_e harus sama dengan jumlah baris y.")

        k_x = p["kX"].to(device=y.device, dtype=y.dtype)
        k_e = p["kE"].to(device=y.device, dtype=y.dtype)
        g0 = p["g0"].to(device=y.device, dtype=y.dtype)
        beta = p["beta"].to(device=y.device, dtype=y.dtype)
        tau_up = p["tau_up"].to(device=y.device, dtype=y.dtype)
        tau_down = p["tau_down"].to(device=y.device, dtype=y.dtype)

        argument = 1.0 + k_x.unsqueeze(0) * c_x + k_e.unsqueeze(0) * c_e
        y_eq = g0.unsqueeze(0) + beta.unsqueeze(0) * torch.log(torch.clamp(argument, min=0.05))
        tau = torch.where(y_eq >= y, tau_up.unsqueeze(0), tau_down.unsqueeze(0))
        return y_dot - (y_eq - y) / tau


    def trainable_parameters(self, include_asymmetric_tau: bool = True):
        params = [self.g0, self.raw_kx, self.raw_ke, self.raw_beta, self.raw_tau_up]
        if self.asymmetric_tau and include_asymmetric_tau:
            params.append(self.raw_tau_down)
        return params

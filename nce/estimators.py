"""Channel estimators with Sionna's interface: est(y, no) -> (h_hat, err_var).

* LS      - Sionna's PUSCHLSChannelEstimator, linear interpolation (lives on Link).
* LMMSE   - Sionna's LMMSEChannelEstimator fed with time and frequency
            covariances measured from the channel itself (a "genie" that knows
            the true speed and delay profile: the best a classic filter can do).
* Neural  - a small residual CNN that takes the LS grid and the noise level and
            predicts a correction. One network is trained over all speeds.
"""
import torch
from sionna.phy import config
from sionna.phy.ofdm import LMMSEChannelEstimator
from torch import nn

from .system import Link, grid


# ---------------------------------------------------------------- LMMSE

@torch.no_grad()
def channel_covariances(link: Link, num_samples: int = 2048, batch_size: int = 256):
    """Empirical frequency (S x S) and time (T x T) covariance of the channel."""
    t, s = link.grid_shape
    cov_f = torch.zeros(s, s, dtype=torch.complex64, device=config.device)
    cov_t = torch.zeros(t, t, dtype=torch.complex64, device=config.device)
    done = 0
    while done < num_samples:
        n = min(batch_size, num_samples - done)
        x, _ = link.tx(n)
        _, h = link.channel(x, torch.ones(n, device=x.device))
        h = grid(h)                                   # [n, T, S]
        f = h.reshape(-1, s)
        cov_f += f.T @ f.conj()
        tt = h.permute(0, 2, 1).reshape(-1, t)
        cov_t += tt.T @ tt.conj()
        done += n
    return cov_t / (num_samples * s), cov_f / (num_samples * t)


def lmmse_estimator(link: Link, num_samples: int = 2048) -> LMMSEChannelEstimator:
    cov_t, cov_f = channel_covariances(link, num_samples)
    return LMMSEChannelEstimator(link.rg, cov_t, cov_f, order="f-t")


# ---------------------------------------------------------------- Neural

class _ResBlock(nn.Module):
    def __init__(self, ch: int):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(ch, ch, 3, padding=1), nn.ReLU(),
            nn.Conv2d(ch, ch, 3, padding=1))

    def forward(self, x):
        return torch.relu(x + self.body(x))


class NeuralEstimator(nn.Module):
    """Refines the LS grid: h_hat = h_ls + CNN(h_ls, noise level).

    Input channels: real(h_ls), imag(h_ls), log10(no) broadcast over the grid.
    The last layer starts at zero, so an untrained network is exactly LS and
    training can only learn a correction on top of it.
    """

    def __init__(self, channels: int = 32, blocks: int = 4):
        super().__init__()
        self.inp = nn.Sequential(nn.Conv2d(3, channels, 3, padding=1), nn.ReLU())
        self.body = nn.Sequential(*[_ResBlock(channels) for _ in range(blocks)])
        self.out = nn.Conv2d(channels, 2, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        # Calibration table: estimation error variance vs SNR, filled after training.
        self.register_buffer("calib_snr_db", torch.tensor([-10.0, 40.0]))
        self.register_buffer("calib_mse", torch.tensor([1.0, 1e-4]))

    def forward(self, h_ls: torch.Tensor, no: torch.Tensor) -> torch.Tensor:
        """h_ls: [B, T, S] complex, no: [B] -> h_hat: [B, T, S] complex."""
        noise = torch.log10(no).view(-1, 1, 1, 1).expand(-1, 1, *h_ls.shape[1:])
        x = torch.cat([h_ls.real.unsqueeze(1), h_ls.imag.unsqueeze(1), noise], dim=1)
        d = self.out(self.body(self.inp(x)))
        return h_ls + torch.complex(d[:, 0], d[:, 1])

    def error_variance(self, no: torch.Tensor) -> torch.Tensor:
        """Expected MSE at each example's SNR, interpolated (in dB) from the calibration table."""
        snr = -10 * torch.log10(no)
        xs, ys = self.calib_snr_db, torch.log10(self.calib_mse)
        snr = snr.clamp(xs[0], xs[-1])
        i = torch.searchsorted(xs, snr).clamp(1, len(xs) - 1)
        w = (snr - xs[i - 1]) / (xs[i] - xs[i - 1])
        return 10 ** (ys[i - 1] + w * (ys[i] - ys[i - 1]))


class NeuralChannelEstimator:
    """Wraps NeuralEstimator so Sionna's PUSCHReceiver can call it like any estimator."""

    def __init__(self, model: NeuralEstimator, link: Link):
        self.model = model.eval()
        self.link = link

    @torch.no_grad()
    def __call__(self, y, no):
        no = torch.as_tensor(no, dtype=torch.float32, device=y.device).reshape(-1).expand(y.shape[0])
        self.model.to(y.device)
        h_ls, _ = self.link.ls(y, no)
        h = self.model(grid(h_ls), no)
        h_hat = h.reshape(h_ls.shape)
        err = self.model.error_variance(no).view(-1, 1, 1, 1, 1, 1, 1).expand(h_hat.shape)
        return h_hat, err.contiguous()


def load_model(path) -> NeuralEstimator:
    state = torch.load(path, map_location="cpu", weights_only=True)
    # Infer the architecture from the weights so any trained size loads.
    channels = state["inp.0.weight"].shape[0]
    blocks = len({k.split(".")[1] for k in state if k.startswith("body.")})
    model = NeuralEstimator(channels, blocks)
    # The calibration table's length is set by training, so size the buffers to match.
    model.calib_snr_db = torch.empty_like(state["calib_snr_db"])
    model.calib_mse = torch.empty_like(state["calib_mse"])
    model.load_state_dict(state)
    return model.eval()

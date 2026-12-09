"""The 5G NR uplink link we test estimators on: PUSCH over a 3GPP CDL channel.

Everything here is plain Sionna. One Link object owns a transmitter, a channel
at a given UE speed and the standard least-squares DMRS estimator.

SNR convention: the channel is normalised to unit average gain and the QAM
symbols have unit energy, so SNR per resource element is simply 1 / no.
"""
from dataclasses import dataclass

import torch
from sionna.phy import config
from sionna.phy.channel import OFDMChannel
from sionna.phy.channel.tr38901 import CDL, PanelArray
from sionna.phy.nr import PUSCHConfig, PUSCHLSChannelEstimator, PUSCHTransmitter

CARRIER_HZ = 3.5e9


def kmh_to_ms(v_kmh: float) -> float:
    return v_kmh / 3.6


def doppler_hz(v_kmh: float, carrier_hz: float = CARRIER_HZ) -> float:
    """Maximum Doppler shift f_D = v * f_c / c."""
    return kmh_to_ms(v_kmh) * carrier_hz / 3e8


def snr_to_no(snr_db, batch_size: int) -> torch.Tensor:
    """Noise variance per example. snr_db may be a number or a tensor of shape [batch_size]."""
    snr_db = torch.as_tensor(snr_db, dtype=torch.float32, device=config.device)
    if snr_db.ndim == 0:
        snr_db = snr_db.expand(batch_size)
    return 10.0 ** (-snr_db / 10.0)


@dataclass(frozen=True)
class SystemConfig:
    n_prb: int = 12                    # 12 PRBs = 144 subcarriers
    scs_khz: int = 30                  # numerology 1, 0.5 ms slot
    mcs_index: int = 14                # 16-QAM, code rate ~0.54 (MCS table 1)
    dmrs_additional_position: int = 1  # DMRS on symbols 2 and 11
    cdl_model: str = "C"               # NLOS, rich multipath
    delay_spread_s: float = 300e-9


def _single_antenna() -> PanelArray:
    return PanelArray(num_rows_per_panel=1, num_cols_per_panel=1, polarization="single",
                      polarization_type="V", antenna_pattern="omni", carrier_frequency=CARRIER_HZ)


class Link:
    """PUSCH transmitter + CDL channel at speeds in [min_kmh, max_kmh] + LS estimator.

    Each example in a batch draws its own speed uniformly in that range, so a
    training link can cover many speeds and a test link pins one speed.
    """

    def __init__(self, min_kmh: float, max_kmh: float | None = None,
                 cfg: SystemConfig = SystemConfig()):
        max_kmh = min_kmh if max_kmh is None else max_kmh
        self.cfg = cfg
        self.min_kmh, self.max_kmh = min_kmh, max_kmh

        pusch = PUSCHConfig()
        pusch.carrier.subcarrier_spacing = cfg.scs_khz
        pusch.carrier.n_size_grid = cfg.n_prb
        pusch.dmrs.additional_position = cfg.dmrs_additional_position
        pusch.tb.mcs_index = cfg.mcs_index
        self.pusch = pusch

        self.tx = PUSCHTransmitter(pusch)
        self.rg = self.tx.resource_grid
        cdl = CDL(cfg.cdl_model, cfg.delay_spread_s, CARRIER_HZ, _single_antenna(),
                  _single_antenna(), "uplink", min_speed=kmh_to_ms(min_kmh),
                  max_speed=kmh_to_ms(max_kmh))
        self.channel = OFDMChannel(cdl, self.rg, normalize_channel=True, return_channel=True)
        self.ls = PUSCHLSChannelEstimator(
            self.rg, pusch.dmrs.length, pusch.dmrs.additional_position,
            pusch.dmrs.num_cdm_groups_without_data, interpolation_type="lin")

    @property
    def grid_shape(self) -> tuple[int, int]:
        return self.rg.num_ofdm_symbols, self.rg.fft_size

    @torch.no_grad()
    def batch(self, batch_size: int, snr_db) -> dict:
        """One batch of transmitted slots.

        Returns x, b (transmitted grid and bits), y (received grid), h (true
        channel, 7-D Sionna shape), no (noise variance per example) and h_ls
        (least-squares estimate, same shape as h).
        """
        x, b = self.tx(batch_size)
        no = snr_to_no(snr_db, batch_size)
        y, h = self.channel(x, no)
        h_ls, _ = self.ls(y, no)
        return {"x": x, "b": b, "y": y, "h": h, "no": no, "h_ls": h_ls}


def grid(h: torch.Tensor) -> torch.Tensor:
    """Squeeze a single-antenna, single-stream 7-D channel to [batch, symbols, subcarriers]."""
    return h[:, 0, 0, 0, 0]


def nmse_db(h_hat: torch.Tensor, h: torch.Tensor) -> float:
    """Normalised mean squared error over the whole batch, in dB."""
    err = (h_hat - h).abs().pow(2).mean()
    return float(10 * torch.log10(err / h.abs().pow(2).mean()))

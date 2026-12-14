"""Model VoxCPM2: nạp từ thư mục cục bộ và đọc một đoạn chữ theo giọng mẫu.

Chép từ gói `voxcpm` 2.0.3 (c) 2026 OpenBMB, Apache-2.0 (xem LICENSE cùng thư mục).
Đã sửa cho LVC Voice:
  - bỏ phần huấn luyện, LoRA, torch.compile, chế độ đọc nối (continuation);
  - nạp weight bằng cách GÁN từ safetensors (bản gốc tốn ~14 GB RAM lúc nạp);
  - tiết kiệm VRAM cho card 6 GB: giải mã tiếng theo từng cửa sổ ngắn, bảng từ vựng và bộ
    mã hoá giọng mẫu (mỗi đoạn chỉ dùng một lần) nằm ở RAM, gỡ weight_norm của VAE;
  - dừng được giữa chừng (`should_cancel`), không in gì ra stderr.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable, List, Optional

import torch
from pydantic import BaseModel
from torch import nn

from ._meta import MetaLinear
from .audio_vae import AudioVAE, AudioVAEConfig
from .layers import CfmConfig, ScalarQuantizationLayer, UnifiedCFM, VoxCPMLocDiT, VoxCPMLocEnc
from .minicpm4 import MiniCPM4Config, MiniCPMModel

logger = logging.getLogger(__name__)

#: Cấu hình + bảng chữ, đi kèm app (tải tay chỉ cần hai file trọng số).
ASSETS = Path(__file__).resolve().parent / "assets"

#: Số ô nhớ tối đa của một lượt đọc (mẫu + chữ + tiếng). Bản gốc để 8192; 2048 đã dư cho
#: mẫu 12 giây + 300 ký tự + ~2 phút tiếng, mà nhẹ VRAM và nhanh hơn.
MAX_LENGTH = 2048

#: Mỗi lần giải mã chừng này "patch" tiếng (1 patch = 0,16 giây). Đo trên RTX 3050 6 GB: để 16
#: là tràn VRAM ở đúng bước cuối, chậm gấp 5 lần so với 4. Tiếng ra y như nhau.
_DECODE_WINDOW = 4


class _EncoderConfig(BaseModel):
    hidden_dim: int = 1024
    ffn_dim: int = 4096
    num_heads: int = 16
    num_layers: int = 4
    kv_channels: Optional[int] = None


class _DitConfig(_EncoderConfig):
    dit_mean_mode: bool = False
    cfm_config: CfmConfig


class VoxCPMConfig(BaseModel):
    lm_config: MiniCPM4Config
    patch_size: int = 4
    feat_dim: int = 64
    residual_lm_num_layers: int = 8
    residual_lm_no_rope: bool = False
    scalar_quantization_latent_dim: int = 512
    scalar_quantization_scale: int = 9
    encoder_config: _EncoderConfig
    dit_config: _DitConfig
    audio_vae_config: Optional[AudioVAEConfig] = None
    max_length: int = 8192


def _drop_weight_norm(module: nn.Module) -> None:
    """weight_norm giữ 2 bản weight và tính lại mỗi lần chạy — chỉ cần lúc huấn luyện."""
    for m in module.modules():
        if hasattr(m, "weight_g"):
            nn.utils.remove_weight_norm(m)


class GenerationStopped(Exception):
    """`should_cancel` trả True giữa lúc đang đọc."""


class CharTokenizer:
    """Bọc tokenizer gốc: token nhiều chữ Hán bị tách thành từng chữ (model học như vậy)."""

    def __init__(self, base) -> None:
        self._base = base
        self._multi = {
            t for t in base.get_vocab() if len(t) >= 2 and all("\u4e00" <= c <= "\u9fff" for c in t)
        }

    def __call__(self, text: str) -> List[int]:
        out: List[str] = []
        for token in self._base.tokenize(text):
            clean = token.replace("\u2581", "")
            out.extend(clean) if clean in self._multi else out.append(token)
        return self._base.convert_tokens_to_ids(out)


class VoxCPM2Model(nn.Module):
    AUDIO_START = 101
    REF_START = 103
    REF_END = 104

    def __init__(self, config: VoxCPMConfig, tokenizer, audio_vae: AudioVAE, device: str, dtype: torch.dtype):
        super().__init__()
        self.patch_size = config.patch_size
        self.device = device
        self.dtype = dtype
        self.max_length = min(config.max_length, MAX_LENGTH)
        self.tokenizer = CharTokenizer(tokenizer)

        lm = config.lm_config
        self.base_lm = MiniCPMModel(lm)
        residual = lm.model_copy(deep=True)
        residual.num_hidden_layers = config.residual_lm_num_layers
        residual.vocab_size = 0
        residual.no_rope = config.residual_lm_no_rope
        self.residual_lm = MiniCPMModel(residual)

        def small(c: _EncoderConfig) -> MiniCPM4Config:
            out = lm.model_copy(deep=True)
            out.hidden_size, out.intermediate_size = c.hidden_dim, c.ffn_dim
            out.num_attention_heads, out.num_hidden_layers = c.num_heads, c.num_layers
            out.kv_channels, out.vocab_size = c.kv_channels, 0
            return out

        self.feat_encoder = VoxCPMLocEnc(small(config.encoder_config), input_dim=config.feat_dim)
        self.feat_decoder = UnifiedCFM(
            in_channels=config.feat_dim,
            cfm_params=config.dit_config.cfm_config,
            estimator=VoxCPMLocDiT(small(config.dit_config), in_channels=config.feat_dim),
            mean_mode=config.dit_config.dit_mean_mode,
        )
        self.fsq_layer = ScalarQuantizationLayer(
            lm.hidden_size, lm.hidden_size,
            config.scalar_quantization_latent_dim, config.scalar_quantization_scale,
        )
        self.enc_to_lm_proj = MetaLinear(config.encoder_config.hidden_dim, lm.hidden_size)
        self.lm_to_dit_proj = MetaLinear(lm.hidden_size, config.dit_config.hidden_dim)
        self.res_to_dit_proj = MetaLinear(lm.hidden_size, config.dit_config.hidden_dim)
        self.fusion_concat_proj = MetaLinear(lm.hidden_size * 2, lm.hidden_size)
        self.stop_proj = MetaLinear(lm.hidden_size, lm.hidden_size)
        self.stop_actn = nn.SiLU()
        self.stop_head = MetaLinear(lm.hidden_size, 2, bias=False)
        self._emb_scale = lm.scale_emb if lm.use_mup else 1.0

        self.audio_vae = audio_vae
        self.encode_sample_rate = audio_vae.sample_rate
        self.sample_rate = audio_vae.out_sample_rate

    # ── Nạp ─────────────────────────────────────────────────────────────────

    @classmethod
    def from_local(cls, path: str | Path, device: str, dtype: torch.dtype = torch.bfloat16) -> "VoxCPM2Model":
        from safetensors.torch import load_file
        from transformers import LlamaTokenizerFast

        path = Path(path)
        config = VoxCPMConfig.model_validate_json((ASSETS / "config.json").read_text(encoding="utf-8"))
        tokenizer = LlamaTokenizerFast.from_pretrained(str(ASSETS))

        vae = AudioVAE(config=config.audio_vae_config)
        vae_state = torch.load(path / "audiovae.pth", map_location="cpu", weights_only=True)
        missing, _ = vae.load_state_dict(vae_state.get("state_dict", vae_state), strict=False)
        if missing:
            raise RuntimeError(f"audiovae.pth thiếu {len(missing)} trọng số, vd {missing[:3]}")
        del vae_state
        _drop_weight_norm(vae)

        model = cls(config, tokenizer, vae, device, dtype)
        # assign=True: tham số DÙNG LUÔN tensor (mmap) của file, không chép qua RAM.
        missing, _ = model.load_state_dict(load_file(str(path / "model.safetensors")), strict=False, assign=True)
        missing = [k for k in missing if not k.startswith("audio_vae.")]
        if missing:
            raise RuntimeError(f"model.safetensors thiếu {len(missing)} trọng số, vd {missing[:3]}")

        model._place(device, dtype)
        return model.eval()

    def _place(self, device: str, dtype: torch.dtype) -> None:
        """Chia model ra card và RAM. Tràn VRAM là chậm gấp nhiều lần chứ không báo lỗi."""
        # Nhân bản để thôi giữ file safetensors (đang mmap) — không thì không xoá được model.
        embed = self.base_lm.embed_tokens
        embed.weight = nn.Parameter(embed.weight.detach().clone().to(dtype), requires_grad=False)
        for lm in (self.base_lm, self.residual_lm, self.feat_encoder.encoder, self.feat_decoder.estimator.decoder):
            if lm.rope_emb is not None:  # bảng dựng sẵn cho 32768 vị trí
                lm.rope_emb.cos_cached = lm.rope_emb.cos_cached[: self.max_length].clone()
                lm.rope_emb.sin_cached = lm.rope_emb.sin_cached[: self.max_length].clone()
        for name, child in self.named_children():
            if name == "audio_vae":
                child.decoder.to(device)
            elif name == "base_lm":
                for sub, part in child.named_children():
                    if sub != "embed_tokens":
                        part.to(device=device, dtype=dtype)
            else:
                child.to(device=device, dtype=dtype)
        for lm in (self.base_lm, self.residual_lm):
            lm.setup_cache(1, self.max_length, device, dtype)

    # ── Giọng mẫu ───────────────────────────────────────────────────────────

    @torch.inference_mode()
    def encode_reference(self, wav: torch.Tensor) -> torch.Tensor:
        """wav mono 16 kHz, 1 chiều → đặc trưng (T, patch, chiều) trên CPU."""
        audio = wav.reshape(1, -1).float()
        patch = self.patch_size * self.audio_vae.chunk_size
        pad = -audio.size(1) % patch
        if pad:
            audio = nn.functional.pad(audio, (0, pad))
        feat = self.audio_vae.encode(audio, self.encode_sample_rate)  # bộ mã hoá nằm ở CPU
        return feat.view(self.audio_vae.latent_dim, -1, self.patch_size).permute(1, 2, 0).contiguous()

    # ── Đọc ─────────────────────────────────────────────────────────────────

    def _prompt(self, ids: List[int], ref: Optional[torch.Tensor]):
        """Chuỗi đầu vào: [mẫu] + chữ + <bắt đầu tiếng>."""
        text = [*ids, self.AUDIO_START]
        zero = torch.zeros(len(text), self.patch_size, self.audio_vae.latent_dim)
        if ref is None:
            tokens, feats, audio_mask = text, zero, [0] * len(text)
        else:
            n, one = ref.size(0), zero[:1]
            tokens = [self.REF_START, *[0] * n, self.REF_END, *text]
            feats = torch.cat([one, ref, one, zero])
            audio_mask = [0, *[1] * n, 0, *[0] * len(text)]
        mask = torch.tensor([audio_mask], dtype=torch.int32, device=self.device)
        return (
            torch.tensor([tokens]),  # ở CPU, cùng chỗ với bảng từ vựng
            1 - mask,
            feats.unsqueeze(0).to(self.device, self.dtype),
            mask,
        )

    @torch.inference_mode()
    def generate(
        self,
        text: str,
        ref: Optional[torch.Tensor] = None,
        *,
        steps: int = 10,
        cfg: float = 2.0,
        badcase_ratio: float = 4.0,
        max_tries: int = 4,
        should_cancel: Optional[Callable[[], bool]] = None,
    ) -> torch.Tensor:
        """Đọc một đoạn, trả tiếng 48 kHz (1 chiều, CPU).

        Model thỉnh thoảng không biết dừng (đọc lặp/ngân mãi): tiếng dài quá
        `badcase_ratio` lần số token chữ thì đọc lại, tối đa `max_tries` lượt.
        """
        ids = self.tokenizer(text)
        prompt = self._prompt(ids, ref)
        room = self.max_length - prompt[0].size(1) - 1
        if room < 8:
            raise ValueError("Đoạn chữ hoặc giọng mẫu quá dài cho một lượt đọc.")
        limit = min(int(len(ids) * badcase_ratio + 10), room)
        for attempt in range(max_tries):
            feats = self._infer(*prompt, max_len=limit, steps=steps, cfg=cfg, should_cancel=should_cancel)
            if feats.size(1) < len(ids) * badcase_ratio:
                break
            logger.info("[VoxCPM2] đoạn dài bất thường (%d/%d), đọc lại lượt %d",
                        feats.size(1), len(ids), attempt + 2)
        return self._decode(feats)

    def _infer(self, tokens, text_mask, feat, feat_mask, *, max_len, steps, cfg, should_cancel,
               min_len: int = 2) -> torch.Tensor:
        feat_embed = self.enc_to_lm_proj(self.feat_encoder(feat))
        text_embed = self.base_lm.embed_tokens(tokens).to(self.device) * self._emb_scale
        tm, fm = text_mask.unsqueeze(-1), feat_mask.unsqueeze(-1)

        enc, cache = self.base_lm(inputs_embeds=tm * text_embed + fm * feat_embed, is_causal=True)
        self.base_lm.kv_cache.fill_caches(cache)
        enc = self.fsq_layer(enc) * fm + enc * tm
        lm_hidden = enc[:, -1, :]
        res, cache = self.residual_lm(
            inputs_embeds=self.fusion_concat_proj(torch.cat((enc, fm * feat_embed), dim=-1)), is_causal=True)
        self.residual_lm.kv_cache.fill_caches(cache)
        res_hidden = res[:, -1, :]
        del enc, res, cache, feat_embed, text_embed

        cond = feat[:, -1, ...]
        out = []
        for i in range(max_len):
            if should_cancel is not None and should_cancel():
                raise GenerationStopped()
            pred = self.feat_decoder(
                mu=torch.cat((self.lm_to_dit_proj(lm_hidden), self.res_to_dit_proj(res_hidden)), dim=-1),
                patch_size=self.patch_size,
                cond=cond.transpose(1, 2).contiguous(),
                n_timesteps=steps,
                cfg_value=cfg,
            ).transpose(1, 2)
            out.append(pred.unsqueeze(1))
            cond = pred
            if i > min_len and self.stop_head(self.stop_actn(self.stop_proj(lm_hidden))).argmax(dim=-1)[0].item() == 1:
                break
            embed = self.enc_to_lm_proj(self.feat_encoder(pred.unsqueeze(1)))[:, 0, :]
            pos = torch.tensor([self.base_lm.kv_cache.step()], device=self.device)
            lm_hidden = self.fsq_layer(self.base_lm.forward_step(embed, pos).clone())
            pos = torch.tensor([self.residual_lm.kv_cache.step()], device=self.device)
            res_hidden = self.residual_lm.forward_step(
                self.fusion_concat_proj(torch.cat((lm_hidden, embed), dim=-1)), pos).clone()
        return torch.cat(out, dim=1)  # (1, T, patch, chiều)

    def _decode(self, feats: torch.Tensor) -> torch.Tensor:
        latent = feats.float().flatten(1, 2).transpose(1, 2)  # (1, chiều, T*patch)
        pieces = []
        with self.audio_vae.streaming_decode() as dec:
            for part in latent.split(_DECODE_WINDOW * self.patch_size, dim=-1):
                pieces.append(dec.decode_chunk(part).reshape(-1).cpu())
        return torch.cat(pieces)

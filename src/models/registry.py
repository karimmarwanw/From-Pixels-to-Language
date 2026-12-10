"""Build models from config by name, so swapping encoders never touches the trainer.

To add an encoder (e.g. resnet50): write the Encoder subclass in src/models/encoders/,
then add one line to ENCODERS. Its config keys go under model.encoder in the YAML.
"""

import logging
from collections.abc import Callable

import torch

from src.models.captioner import Captioner
from src.models.classifier import Classifier
from src.models.colorizer import Colorizer
from src.models.encoders.base import Encoder
from src.models.encoders.resnet50 import ResNet50Encoder
from src.models.encoders.scratch_cnn import ScratchCNN
from src.models.heads.caption_decoder import CaptionDecoder
from src.models.heads.classification import ClassificationHead
from src.models.heads.unet_decoder import UNetDecoder
from src.utils.config import DataConfig, ModelConfig

logger = logging.getLogger(__name__)

ENCODERS: dict[str, Callable[..., Encoder]] = {
    "scratch_cnn": ScratchCNN,
    "resnet50": ResNet50Encoder,
}


def build_encoder(name: str, **kwargs) -> Encoder:
    if name not in ENCODERS:
        raise ValueError(f"Unknown encoder {name!r}; available: {sorted(ENCODERS)}")
    return ENCODERS[name](**kwargs)


def build_classifier(cfg: ModelConfig, num_classes: int) -> Classifier:
    """Encoder from cfg.name + cfg.encoder, head with cfg.dropout; frozen encoder if cfg.freeze_encoder."""
    encoder = build_encoder(cfg.name, **cfg.encoder)
    if cfg.freeze_encoder:
        encoder.freeze()
    return Classifier(encoder, ClassificationHead(encoder.out_dim, num_classes, cfg.dropout))


def load_encoder_weights(encoder: Encoder, path: str) -> None:
    """Copy the encoder part of a trained model checkpoint (keys "encoder.*") into `encoder`.

    Used to start colorization from the Phase 1 classifier (81.8% val), whose encoder already
    learned bird features. The classification head is ignored.
    """
    state = torch.load(path, map_location="cpu", weights_only=False)["model"]
    enc_state = {k.removeprefix("encoder."): v for k, v in state.items() if k.startswith("encoder.")}
    if not enc_state:
        raise ValueError(f"{path} has no encoder.* weights")
    encoder.load_state_dict(enc_state)
    logger.info("Loaded encoder weights from %s (%d tensors)", path, len(enc_state))


def build_colorizer(cfg: ModelConfig, data: DataConfig) -> Colorizer:
    """Encoder from cfg.name + cfg.encoder (+ cfg.encoder_from weights), U-Net decoder with cfg.decoder_channels.

    cfg.freeze_encoder=True: only the decoder trains (the "frozen" experiment); False: fine-tune both.
    """
    encoder = build_encoder(cfg.name, **cfg.encoder)
    if cfg.encoder_from:
        load_encoder_weights(encoder, cfg.encoder_from)
    if cfg.freeze_encoder:
        encoder.freeze()
    decoder = UNetDecoder(encoder.stage_channels, input_channels=1, decoder_channels=cfg.decoder_channels)
    return Colorizer(encoder, decoder, tuple(data.imagenet_mean), tuple(data.imagenet_std))


def build_captioner(cfg: ModelConfig, vocab_size: int, bos_id: int, eos_id: int) -> Captioner:
    """Encoder from cfg.name + cfg.encoder (+ cfg.encoder_from weights), ALWAYS frozen, + LSTM decoder with attention.

    The project description asks for a frozen encoder in captioning, so cfg.freeze_encoder is not read here.
    """
    encoder = build_encoder(cfg.name, **cfg.encoder)
    if cfg.encoder_from:
        load_encoder_weights(encoder, cfg.encoder_from)  # Phase 1 classifier (81.8% val)
    encoder.freeze()
    decoder = CaptionDecoder(vocab_size, feat_dim=encoder.stage_channels[-1], embed_dim=cfg.embed_dim,
                             hidden_dim=cfg.hidden_dim, attn_dim=cfg.attn_dim, dropout=cfg.dropout)
    return Captioner(encoder, decoder, bos_id, eos_id)

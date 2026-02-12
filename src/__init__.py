"""
LiquidGPT - Integración de Liquid Neural Networks con GPT

Este paquete proporciona herramientas para crear modelos híbridos que combinan
la arquitectura Transformer de GPT con capas neuronales líquidas (LTC/CfC).

Módulos:
    - config: Configuraciones del modelo
    - liquid_layers: Capas líquidas individuales
    - liquid_gpt_model: Modelo híbrido LiquidGPT
    - training_utils: Utilidades de entrenamiento
"""

from .config import LiquidGPTConfig
from .liquid_layers import (
    LiquidFFN,
    LiquidAttentionEnhancer,
    LiquidSequenceProcessor,
)
from .liquid_gpt_model import (
    LiquidGPTBlock,
    LiquidGPT2Model,
    LiquidGPT2LMHeadModel,
)

__version__ = "0.1.0"
__all__ = [
    "LiquidGPTConfig",
    "LiquidFFN",
    "LiquidAttentionEnhancer",
    "LiquidSequenceProcessor",
    "LiquidGPTBlock",
    "LiquidGPT2Model",
    "LiquidGPT2LMHeadModel",
]

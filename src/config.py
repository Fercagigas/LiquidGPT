"""
Configuración para modelos LiquidGPT.

Define las configuraciones para integrar capas líquidas (LTC/CfC) 
en arquitecturas GPT/Transformer.
"""

from dataclasses import dataclass, field
from typing import Literal, Optional
from enum import Enum


class LiquidLayerType(str, Enum):
    """Tipos de capas líquidas disponibles."""
    CFC = "cfc"      # Closed-form Continuous-time (más rápido)
    LTC = "ltc"      # Liquid Time-Constant (más expresivo)


class LiquidIntegrationMode(str, Enum):
    """Modos de integración de capas líquidas en el transformer."""
    REPLACE_FFN = "replace_ffn"           # Reemplaza MLP con capa líquida
    PARALLEL_FFN = "parallel_ffn"         # Capa líquida en paralelo al MLP
    POST_ATTENTION = "post_attention"     # Después de attention, antes de FFN
    POST_BLOCK = "post_block"             # Después de cada bloque transformer
    FINAL_ONLY = "final_only"             # Solo al final del modelo


class WiringType(str, Enum):
    """Tipos de cableado para las capas líquidas."""
    FULLY_CONNECTED = "fully_connected"   # Conexiones densas
    AUTO_NCP = "auto_ncp"                 # Cableado NCP automático
    CUSTOM_NCP = "custom_ncp"             # Cableado NCP personalizado


@dataclass
class LiquidLayerConfig:
    """Configuración de una capa líquida individual."""
    
    layer_type: LiquidLayerType = LiquidLayerType.CFC
    """Tipo de capa líquida (CfC o LTC)."""
    
    units: int = 256
    """Número de unidades/neuronas en la capa líquida."""
    
    wiring_type: WiringType = WiringType.FULLY_CONNECTED
    """Tipo de cableado entre neuronas."""
    
    # Parámetros específicos de NCP wiring
    ncp_inter_neurons: int = 16
    """Número de inter-neuronas para NCP wiring."""
    
    ncp_command_neurons: int = 8
    """Número de command-neuronas para NCP wiring."""
    
    ncp_motor_neurons: int = 4
    """Número de motor-neuronas para NCP wiring."""
    
    ncp_sensory_fanout: int = 4
    """Conexiones de salida por neurona sensorial."""
    
    ncp_inter_fanout: int = 4
    """Conexiones de salida por inter-neurona."""
    
    ncp_recurrent_command: int = 4
    """Conexiones recurrentes entre command-neuronas."""
    
    ncp_motor_fanin: int = 4
    """Conexiones de entrada por motor-neurona."""
    
    # Parámetros CfC específicos
    cfc_mode: Literal["default", "pure", "no_gate"] = "default"
    """Modo de operación del CfC."""
    
    backbone_units: int = 128
    """Unidades en la red backbone del CfC."""
    
    backbone_layers: int = 1
    """Número de capas en el backbone."""
    
    backbone_dropout: float = 0.0
    """Dropout en el backbone."""
    
    # Parámetros LTC específicos
    ltc_ode_unfolds: int = 6
    """Número de pasos de integración ODE para LTC."""
    
    # Parámetros generales
    return_sequences: bool = True
    """Si devolver toda la secuencia o solo el último estado."""
    
    mixed_memory: bool = False
    """Usar memoria mixta (parte fija, parte dinámica)."""


@dataclass
class LiquidGPTConfig:
    """
    Configuración completa para un modelo LiquidGPT.
    
    Combina la configuración del modelo base GPT con las capas líquidas.
    """
    
    # === Configuración del modelo base ===
    base_model: str = "gpt2"
    """Modelo base de Hugging Face a utilizar."""
    
    vocab_size: int = 50257
    """Tamaño del vocabulario."""
    
    n_positions: int = 1024
    """Longitud máxima de secuencia."""
    
    n_embd: int = 768
    """Dimensión de embeddings."""
    
    n_layer: int = 12
    """Número de capas transformer."""
    
    n_head: int = 12
    """Número de cabezas de atención."""
    
    # === Configuración de integración líquida ===
    integration_mode: LiquidIntegrationMode = LiquidIntegrationMode.PARALLEL_FFN
    """Cómo integrar las capas líquidas en el transformer."""
    
    liquid_layers_indices: Optional[list[int]] = None
    """Índices de bloques donde añadir capas líquidas. None = todos."""
    
    liquid_layer_config: LiquidLayerConfig = field(default_factory=LiquidLayerConfig)
    """Configuración de las capas líquidas."""
    
    liquid_dropout: float = 0.1
    """Dropout después de las capas líquidas."""
    
    liquid_residual: bool = True
    """Usar conexiones residuales con las capas líquidas."""
    
    liquid_layernorm: bool = True
    """Aplicar LayerNorm antes de las capas líquidas."""
    
    # === Configuración de fusión ===
    fusion_method: Literal["add", "concat", "gate", "attention"] = "gate"
    """Método para combinar salidas de transformer y líquidas."""
    
    fusion_hidden_dim: Optional[int] = None
    """Dimensión oculta para métodos de fusión complejos."""
    
    # === Configuración de entrenamiento ===
    freeze_base_model: bool = False
    """Congelar pesos del modelo base durante entrenamiento."""
    
    freeze_liquid_layers: bool = False
    """Congelar pesos de las capas líquidas."""
    
    gradient_checkpointing: bool = False
    """Usar gradient checkpointing para ahorrar memoria."""
    
    # === Configuración de inferencia ===
    liquid_state_initialization: Literal["zeros", "learned", "from_embedding"] = "zeros"
    """Cómo inicializar el estado oculto de las capas líquidas."""
    
    def __post_init__(self):
        """Validar y ajustar configuración."""
        if self.fusion_hidden_dim is None:
            self.fusion_hidden_dim = self.n_embd
        
        if self.liquid_layers_indices is None:
            self.liquid_layers_indices = list(range(self.n_layer))
        
        # Ajustar unidades de capa líquida para que coincidan con dimensión del modelo
        if self.liquid_layer_config.units != self.n_embd:
            self.liquid_layer_config.units = self.n_embd
    
    @classmethod
    def from_pretrained(cls, model_name: str, **kwargs) -> "LiquidGPTConfig":
        """
        Crear configuración basada en un modelo preentrenado.
        
        Args:
            model_name: Nombre del modelo en Hugging Face
            **kwargs: Parámetros adicionales para sobrescribir
            
        Returns:
            Configuración LiquidGPT
        """
        # Configuraciones predefinidas para modelos comunes
        model_configs = {
            "gpt2": {
                "vocab_size": 50257,
                "n_positions": 1024,
                "n_embd": 768,
                "n_layer": 12,
                "n_head": 12,
            },
            "gpt2-medium": {
                "vocab_size": 50257,
                "n_positions": 1024,
                "n_embd": 1024,
                "n_layer": 24,
                "n_head": 16,
            },
            "gpt2-large": {
                "vocab_size": 50257,
                "n_positions": 1024,
                "n_embd": 1280,
                "n_layer": 36,
                "n_head": 20,
            },
            "gpt2-xl": {
                "vocab_size": 50257,
                "n_positions": 1024,
                "n_embd": 1600,
                "n_layer": 48,
                "n_head": 25,
            },
        }
        
        base_config = model_configs.get(model_name, model_configs["gpt2"])
        base_config["base_model"] = model_name
        base_config.update(kwargs)
        
        return cls(**base_config)
    
    def to_dict(self) -> dict:
        """Convertir configuración a diccionario."""
        return {
            "base_model": self.base_model,
            "vocab_size": self.vocab_size,
            "n_positions": self.n_positions,
            "n_embd": self.n_embd,
            "n_layer": self.n_layer,
            "n_head": self.n_head,
            "integration_mode": self.integration_mode.value,
            "liquid_layers_indices": self.liquid_layers_indices,
            "liquid_dropout": self.liquid_dropout,
            "liquid_residual": self.liquid_residual,
            "liquid_layernorm": self.liquid_layernorm,
            "fusion_method": self.fusion_method,
            "fusion_hidden_dim": self.fusion_hidden_dim,
            "freeze_base_model": self.freeze_base_model,
            "freeze_liquid_layers": self.freeze_liquid_layers,
            "gradient_checkpointing": self.gradient_checkpointing,
            "liquid_state_initialization": self.liquid_state_initialization,
            "liquid_layer": {
                "layer_type": self.liquid_layer_config.layer_type.value,
                "units": self.liquid_layer_config.units,
                "wiring_type": self.liquid_layer_config.wiring_type.value,
                "cfc_mode": self.liquid_layer_config.cfc_mode,
                "backbone_units": self.liquid_layer_config.backbone_units,
                "backbone_layers": self.liquid_layer_config.backbone_layers,
                "return_sequences": self.liquid_layer_config.return_sequences,
            }
        }


# Configuraciones predefinidas para casos de uso comunes
LIQUID_GPT_SMALL = LiquidGPTConfig.from_pretrained(
    "gpt2",
    integration_mode=LiquidIntegrationMode.PARALLEL_FFN,
    fusion_method="gate",
)

LIQUID_GPT_MEDIUM = LiquidGPTConfig.from_pretrained(
    "gpt2-medium",
    integration_mode=LiquidIntegrationMode.PARALLEL_FFN,
    fusion_method="gate",
)

LIQUID_GPT_EFFICIENT = LiquidGPTConfig.from_pretrained(
    "gpt2",
    integration_mode=LiquidIntegrationMode.FINAL_ONLY,
    fusion_method="add",
)

LIQUID_GPT_EXPERIMENTAL = LiquidGPTConfig.from_pretrained(
    "gpt2",
    integration_mode=LiquidIntegrationMode.REPLACE_FFN,
    liquid_layers_indices=[6, 7, 8, 9, 10, 11],  # Solo últimas 6 capas
    fusion_method="attention",
)

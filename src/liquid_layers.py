"""
Capas líquidas para integración con arquitecturas Transformer.

Este módulo implementa diferentes tipos de capas líquidas que pueden
integrarse en modelos GPT/Transformer usando la librería NCP.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union
from ncps.wirings import AutoNCP, NCP, FullyConnected, Wiring
from ncps.torch import CfC, LTC

try:
    from .config import LiquidLayerConfig, LiquidLayerType, WiringType
except ImportError:
    from config import LiquidLayerConfig, LiquidLayerType, WiringType


def create_wiring(config: LiquidLayerConfig, input_size: int) -> Union[Wiring, int]:
    """
    Crea el patrón de cableado para las capas líquidas.
    
    Args:
        config: Configuración de la capa líquida
        input_size: Tamaño de entrada (usado para NCP)
        
    Returns:
        Objeto Wiring o int (para fully connected)
    """
    if config.wiring_type == WiringType.FULLY_CONNECTED:
        return config.units
    
    elif config.wiring_type == WiringType.AUTO_NCP:
        return AutoNCP(
            units=config.units,
            output_size=config.ncp_motor_neurons,
        )
    
    elif config.wiring_type == WiringType.CUSTOM_NCP:
        wiring = NCP(
            inter_neurons=config.ncp_inter_neurons,
            command_neurons=config.ncp_command_neurons,
            motor_neurons=config.ncp_motor_neurons,
            sensory_fanout=config.ncp_sensory_fanout,
            inter_fanout=config.ncp_inter_fanout,
            recurrent_command_synapses=config.ncp_recurrent_command,
            motor_fanin=config.ncp_motor_fanin,
        )
        return wiring
    
    return config.units


def create_liquid_cell(
    config: LiquidLayerConfig,
    input_size: int,
    wiring: Union[Wiring, int],
) -> nn.Module:
    """
    Crea una celda líquida (CfC o LTC) según la configuración.
    
    Args:
        config: Configuración de la capa
        input_size: Tamaño de la entrada
        wiring: Patrón de cableado
        
    Returns:
        Módulo CfC o LTC
    """
    if config.layer_type == LiquidLayerType.CFC:
        return CfC(
            input_size=input_size,
            units=wiring,
            return_sequences=config.return_sequences,
            mixed_memory=config.mixed_memory,
            mode=config.cfc_mode,
            backbone_units=config.backbone_units,
            backbone_layers=config.backbone_layers,
            backbone_dropout=config.backbone_dropout,
        )
    else:  # LTC
        return LTC(
            input_size=input_size,
            units=wiring,
            return_sequences=config.return_sequences,
            mixed_memory=config.mixed_memory,
            ode_unfolds=config.ltc_ode_unfolds,
        )


class LiquidFFN(nn.Module):
    """
    Feed-Forward Network Líquida.
    
    Reemplaza o complementa el MLP estándar del transformer con una capa líquida.
    Procesa la secuencia de forma recurrente, capturando dependencias temporales.
    """
    
    def __init__(
        self,
        hidden_size: int,
        config: Optional[LiquidLayerConfig] = None,
        dropout: float = 0.1,
    ):
        """
        Args:
            hidden_size: Dimensión del modelo (n_embd en GPT)
            config: Configuración de la capa líquida
            dropout: Tasa de dropout
        """
        super().__init__()
        
        self.hidden_size = hidden_size
        self.config = config or LiquidLayerConfig(units=hidden_size)
        
        # Proyección de entrada
        self.input_proj = nn.Linear(hidden_size, hidden_size)
        
        # Capa líquida principal
        wiring = create_wiring(self.config, hidden_size)
        self.liquid_cell = create_liquid_cell(self.config, hidden_size, wiring)
        
        # Obtener tamaño de salida real de la capa líquida
        if isinstance(wiring, Wiring):
            liquid_output_size = wiring.output_dim
        else:
            liquid_output_size = wiring
        
        # Proyección de salida para volver a hidden_size
        self.output_proj = nn.Linear(liquid_output_size, hidden_size)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        hidden_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass de la FFN líquida.
        
        Args:
            hidden_states: Tensor de entrada [batch, seq_len, hidden_size]
            hidden_state: Estado oculto previo [batch, units] (opcional)
            
        Returns:
            Tuple de (salida, nuevo estado oculto)
        """
        batch_size, seq_len, _ = hidden_states.shape
        
        # Proyectar entrada
        x = self.input_proj(hidden_states)
        x = F.gelu(x)
        
        # Procesar con capa líquida
        if hidden_state is None:
            liquid_out, new_hidden = self.liquid_cell(x)
        else:
            liquid_out, new_hidden = self.liquid_cell(x, hidden_state)
        
        # Proyectar salida
        output = self.output_proj(liquid_out)
        output = self.dropout(output)
        
        return output, new_hidden


class LiquidAttentionEnhancer(nn.Module):
    """
    Mejora las salidas de atención con procesamiento líquido.
    
    Toma la salida del mecanismo de atención y la refina usando
    dinámica líquida temporal, permitiendo capturar dependencias
    que la atención estándar podría perder.
    """
    
    def __init__(
        self,
        hidden_size: int,
        config: Optional[LiquidLayerConfig] = None,
        num_heads: int = 8,
        dropout: float = 0.1,
    ):
        """
        Args:
            hidden_size: Dimensión del modelo
            config: Configuración de la capa líquida
            num_heads: Número de "cabezas" líquidas paralelas
            dropout: Tasa de dropout
        """
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.config = config or LiquidLayerConfig(units=self.head_dim)
        
        # Actualizar config con dimensión por cabeza
        self.config.units = self.head_dim
        
        # Crear una capa líquida por cabeza
        self.liquid_heads = nn.ModuleList([
            self._create_liquid_head() for _ in range(num_heads)
        ])
        
        # Proyección de fusión
        self.fusion_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)
    
    def _create_liquid_head(self) -> nn.Module:
        """Crea un módulo líquido para una cabeza."""
        wiring = create_wiring(self.config, self.head_dim)
        return create_liquid_cell(self.config, self.head_dim, wiring)
    
    def forward(
        self,
        attention_output: torch.Tensor,
        hidden_states: Optional[list] = None,
    ) -> Tuple[torch.Tensor, list]:
        """
        Forward pass del enhancer.
        
        Args:
            attention_output: Salida del attention [batch, seq_len, hidden_size]
            hidden_states: Lista de estados ocultos por cabeza (opcional)
            
        Returns:
            Tuple de (salida mejorada, nuevos estados ocultos)
        """
        batch_size, seq_len, _ = attention_output.shape
        
        # Dividir en cabezas
        x = attention_output.view(batch_size, seq_len, self.num_heads, self.head_dim)
        x = x.permute(0, 2, 1, 3)  # [batch, heads, seq, head_dim]
        
        # Inicializar estados si no se proporcionan
        if hidden_states is None:
            hidden_states = [None] * self.num_heads
        
        # Procesar cada cabeza
        head_outputs = []
        new_hidden_states = []
        
        for i, (head, liquid_head) in enumerate(zip(
            x.unbind(dim=1), self.liquid_heads
        )):
            # head: [batch, seq, head_dim]
            if hidden_states[i] is None:
                out, h = liquid_head(head)
            else:
                out, h = liquid_head(head, hidden_states[i])
            head_outputs.append(out)
            new_hidden_states.append(h)
        
        # Concatenar cabezas
        output = torch.stack(head_outputs, dim=1)  # [batch, heads, seq, head_dim]
        output = output.permute(0, 2, 1, 3).contiguous()  # [batch, seq, heads, head_dim]
        output = output.view(batch_size, seq_len, self.hidden_size)
        
        # Proyección final
        output = self.fusion_proj(output)
        output = self.dropout(output)
        
        return output, new_hidden_states


class LiquidSequenceProcessor(nn.Module):
    """
    Procesador de secuencia líquido de propósito general.
    
    Puede usarse como capa final después del transformer o como
    procesador independiente de secuencias.
    """
    
    def __init__(
        self,
        input_size: int,
        output_size: int,
        config: Optional[LiquidLayerConfig] = None,
        bidirectional: bool = False,
        dropout: float = 0.1,
    ):
        """
        Args:
            input_size: Tamaño de entrada
            output_size: Tamaño de salida deseado
            config: Configuración de la capa líquida
            bidirectional: Si usar procesamiento bidireccional
            dropout: Tasa de dropout
        """
        super().__init__()
        
        self.input_size = input_size
        self.output_size = output_size
        self.bidirectional = bidirectional
        self.config = config or LiquidLayerConfig(units=output_size)
        
        # Capa líquida forward
        wiring_fw = create_wiring(self.config, input_size)
        self.liquid_forward = create_liquid_cell(self.config, input_size, wiring_fw)
        
        # Capa líquida backward (si bidireccional)
        if bidirectional:
            wiring_bw = create_wiring(self.config, input_size)
            self.liquid_backward = create_liquid_cell(self.config, input_size, wiring_bw)
        
        # Obtener tamaño de salida de la capa líquida
        if isinstance(wiring_fw, Wiring):
            liquid_out_size = wiring_fw.output_dim
        else:
            liquid_out_size = wiring_fw
        
        # Proyección de salida
        proj_input_size = liquid_out_size * (2 if bidirectional else 1)
        self.output_proj = nn.Linear(proj_input_size, output_size)
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(output_size)
    
    def forward(
        self,
        x: torch.Tensor,
        hidden_state_fw: Optional[torch.Tensor] = None,
        hidden_state_bw: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass.
        
        Args:
            x: Entrada [batch, seq_len, input_size]
            hidden_state_fw: Estado forward previo
            hidden_state_bw: Estado backward previo
            
        Returns:
            Tuple de (salida, estado_fw, estado_bw)
        """
        # Forward pass
        if hidden_state_fw is None:
            out_fw, h_fw = self.liquid_forward(x)
        else:
            out_fw, h_fw = self.liquid_forward(x, hidden_state_fw)
        
        if self.bidirectional:
            # Invertir secuencia para backward
            x_reversed = torch.flip(x, dims=[1])
            
            if hidden_state_bw is None:
                out_bw, h_bw = self.liquid_backward(x_reversed)
            else:
                out_bw, h_bw = self.liquid_backward(x_reversed, hidden_state_bw)
            
            # Re-invertir salida backward
            out_bw = torch.flip(out_bw, dims=[1])
            
            # Concatenar
            output = torch.cat([out_fw, out_bw], dim=-1)
        else:
            output = out_fw
            h_bw = None
        
        # Proyectar a tamaño de salida
        output = self.output_proj(output)
        output = self.dropout(output)
        output = self.layer_norm(output)
        
        return output, h_fw, h_bw


class LiquidGate(nn.Module):
    """
    Gate líquida para combinar información de múltiples fuentes.
    
    Aprende dinámicamente cuánto peso dar a cada fuente de información
    basándose en el contexto temporal.
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_sources: int = 2,
        config: Optional[LiquidLayerConfig] = None,
    ):
        """
        Args:
            hidden_size: Dimensión de las fuentes
            num_sources: Número de fuentes a combinar
            config: Configuración de la capa líquida
        """
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_sources = num_sources
        self.config = config or LiquidLayerConfig(units=hidden_size)
        
        # Proyección de las fuentes concatenadas
        self.input_proj = nn.Linear(hidden_size * num_sources, hidden_size)
        
        # Capa líquida para generar pesos
        wiring = create_wiring(self.config, hidden_size)
        self.liquid_gate = create_liquid_cell(self.config, hidden_size, wiring)
        
        # Proyección a pesos por fuente
        if isinstance(wiring, Wiring):
            gate_input = wiring.output_dim
        else:
            gate_input = wiring
        self.weight_proj = nn.Linear(gate_input, num_sources)
    
    def forward(
        self,
        *sources: torch.Tensor,
        hidden_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Combina múltiples fuentes con pesos aprendidos dinámicamente.
        
        Args:
            *sources: Tensores de fuente [batch, seq, hidden_size]
            hidden_state: Estado oculto previo
            
        Returns:
            Tuple de (salida combinada, nuevo estado)
        """
        assert len(sources) == self.num_sources
        
        # Concatenar fuentes
        concat = torch.cat(sources, dim=-1)  # [batch, seq, hidden*num_sources]
        
        # Proyectar
        x = self.input_proj(concat)
        x = F.gelu(x)
        
        # Obtener pesos dinámicos
        if hidden_state is None:
            gate_out, new_hidden = self.liquid_gate(x)
        else:
            gate_out, new_hidden = self.liquid_gate(x, hidden_state)
        
        # Calcular pesos normalizados
        weights = self.weight_proj(gate_out)
        weights = F.softmax(weights, dim=-1)  # [batch, seq, num_sources]
        
        # Combinar fuentes
        stacked = torch.stack(sources, dim=-1)  # [batch, seq, hidden, num_sources]
        weights = weights.unsqueeze(-2)  # [batch, seq, 1, num_sources]
        
        output = (stacked * weights).sum(dim=-1)  # [batch, seq, hidden]
        
        return output, new_hidden


class AdaptiveLiquidLayer(nn.Module):
    """
    Capa líquida adaptativa que ajusta su comportamiento 
    según las características de la entrada.
    
    Combina múltiples tipos de cableado y aprende a seleccionar
    el más apropiado para cada entrada.
    """
    
    def __init__(
        self,
        hidden_size: int,
        num_wirings: int = 3,
        dropout: float = 0.1,
    ):
        """
        Args:
            hidden_size: Dimensión del modelo
            num_wirings: Número de patrones de cableado diferentes
            dropout: Tasa de dropout
        """
        super().__init__()
        
        self.hidden_size = hidden_size
        self.num_wirings = num_wirings
        
        # Crear diferentes tipos de capas líquidas
        self.liquid_layers = nn.ModuleList()
        
        # Fully Connected CfC
        self.liquid_layers.append(CfC(
            input_size=hidden_size,
            units=hidden_size,
            return_sequences=True,
        ))
        
        # AutoNCP CfC
        if num_wirings > 1:
            wiring = AutoNCP(units=hidden_size, output_size=hidden_size // 4)
            self.liquid_layers.append(CfC(
                input_size=hidden_size,
                units=wiring,
                return_sequences=True,
            ))
        
        # LTC (más expresivo pero más lento)
        if num_wirings > 2:
            self.liquid_layers.append(LTC(
                input_size=hidden_size,
                units=hidden_size,
                return_sequences=True,
            ))
        
        # Red de selección
        self.selector = nn.Sequential(
            nn.Linear(hidden_size, hidden_size // 2),
            nn.GELU(),
            nn.Linear(hidden_size // 2, num_wirings),
        )
        
        # Proyecciones de salida para cada capa
        self.output_projs = nn.ModuleList([
            nn.Linear(hidden_size if i != 1 else hidden_size // 4, hidden_size)
            for i in range(min(num_wirings, 3))
        ])
        
        self.dropout = nn.Dropout(dropout)
    
    def forward(
        self,
        x: torch.Tensor,
        hidden_states: Optional[list] = None,
    ) -> Tuple[torch.Tensor, list]:
        """
        Forward pass adaptativo.
        
        Args:
            x: Entrada [batch, seq, hidden_size]
            hidden_states: Lista de estados ocultos
            
        Returns:
            Tuple de (salida, nuevos estados)
        """
        batch_size, seq_len, _ = x.shape
        
        if hidden_states is None:
            hidden_states = [None] * self.num_wirings
        
        # Calcular pesos de selección basados en media de la secuencia
        selector_input = x.mean(dim=1)  # [batch, hidden]
        selection_weights = F.softmax(self.selector(selector_input), dim=-1)
        selection_weights = selection_weights.unsqueeze(1).unsqueeze(-1)
        # [batch, 1, num_wirings, 1]
        
        # Procesar con cada capa líquida
        outputs = []
        new_hidden_states = []
        
        for i, (layer, proj) in enumerate(zip(self.liquid_layers, self.output_projs)):
            if hidden_states[i] is None:
                out, h = layer(x)
            else:
                out, h = layer(x, hidden_states[i])
            
            out = proj(out)
            outputs.append(out)
            new_hidden_states.append(h)
        
        # Combinar salidas con pesos
        stacked = torch.stack(outputs, dim=2)  # [batch, seq, num_wirings, hidden]
        output = (stacked * selection_weights).sum(dim=2)
        
        output = self.dropout(output)
        
        return output, new_hidden_states

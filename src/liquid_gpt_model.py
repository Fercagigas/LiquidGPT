"""
Modelo híbrido LiquidGPT.

Combina la arquitectura GPT-2 de Transformers con capas neuronales líquidas
para crear un modelo con capacidades de procesamiento temporal mejoradas.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, Union, List, Dict, Any
from dataclasses import dataclass

try:
    from transformers import GPT2Model, GPT2LMHeadModel, GPT2Config
    from transformers.modeling_outputs import (
        BaseModelOutputWithPastAndCrossAttentions,
        CausalLMOutputWithCrossAttentions,
    )
    HAS_TRANSFORMERS = True
except ImportError:
    HAS_TRANSFORMERS = False

try:
    from .config import LiquidGPTConfig, LiquidIntegrationMode
    from .liquid_layers import (
        LiquidFFN,
        LiquidAttentionEnhancer,
        LiquidSequenceProcessor,
        LiquidGate,
        AdaptiveLiquidLayer,
    )
except ImportError:
    from config import LiquidGPTConfig, LiquidIntegrationMode
    from liquid_layers import (
        LiquidFFN,
        LiquidAttentionEnhancer,
        LiquidSequenceProcessor,
        LiquidGate,
        AdaptiveLiquidLayer,
    )


@dataclass
class LiquidGPTOutput:
    """Salida del modelo LiquidGPT."""
    last_hidden_state: torch.Tensor
    liquid_hidden_states: Optional[List[torch.Tensor]] = None
    past_key_values: Optional[Tuple] = None
    hidden_states: Optional[Tuple[torch.Tensor]] = None
    attentions: Optional[Tuple[torch.Tensor]] = None


@dataclass
class LiquidCausalLMOutput:
    """Salida del modelo LiquidGPT para language modeling."""
    loss: Optional[torch.Tensor] = None
    logits: torch.Tensor = None
    liquid_hidden_states: Optional[List[torch.Tensor]] = None
    past_key_values: Optional[Tuple] = None
    hidden_states: Optional[Tuple[torch.Tensor]] = None
    attentions: Optional[Tuple[torch.Tensor]] = None


class LiquidFusionLayer(nn.Module):
    """
    Capa de fusión para combinar salidas del transformer y capas líquidas.
    
    Soporta múltiples estrategias de fusión: suma, concatenación, gate, attention.
    """
    
    def __init__(
        self,
        hidden_size: int,
        fusion_method: str = "gate",
        dropout: float = 0.1,
    ):
        super().__init__()
        
        self.hidden_size = hidden_size
        self.fusion_method = fusion_method
        
        if fusion_method == "concat":
            self.proj = nn.Linear(hidden_size * 2, hidden_size)
        
        elif fusion_method == "gate":
            self.gate = nn.Sequential(
                nn.Linear(hidden_size * 2, hidden_size),
                nn.Sigmoid(),
            )
        
        elif fusion_method == "attention":
            self.query = nn.Linear(hidden_size, hidden_size)
            self.key = nn.Linear(hidden_size, hidden_size)
            self.value = nn.Linear(hidden_size, hidden_size)
            self.scale = hidden_size ** -0.5
        
        self.dropout = nn.Dropout(dropout)
        self.layer_norm = nn.LayerNorm(hidden_size)
    
    def forward(
        self,
        transformer_output: torch.Tensor,
        liquid_output: torch.Tensor,
    ) -> torch.Tensor:
        """
        Fusiona las salidas del transformer y la capa líquida.
        
        Args:
            transformer_output: Salida del transformer [batch, seq, hidden]
            liquid_output: Salida de la capa líquida [batch, seq, hidden]
            
        Returns:
            Tensor fusionado [batch, seq, hidden]
        """
        if self.fusion_method == "add":
            output = transformer_output + liquid_output
        
        elif self.fusion_method == "concat":
            concat = torch.cat([transformer_output, liquid_output], dim=-1)
            output = self.proj(concat)
        
        elif self.fusion_method == "gate":
            concat = torch.cat([transformer_output, liquid_output], dim=-1)
            gate = self.gate(concat)
            output = gate * transformer_output + (1 - gate) * liquid_output
        
        elif self.fusion_method == "attention":
            # Cross-attention entre transformer y liquid
            q = self.query(transformer_output)
            k = self.key(liquid_output)
            v = self.value(liquid_output)
            
            attn_weights = torch.matmul(q, k.transpose(-2, -1)) * self.scale
            attn_weights = F.softmax(attn_weights, dim=-1)
            attn_output = torch.matmul(attn_weights, v)
            
            output = transformer_output + attn_output
        
        else:
            output = transformer_output + liquid_output
        
        output = self.dropout(output)
        output = self.layer_norm(output)
        
        return output


class LiquidGPTBlock(nn.Module):
    """
    Bloque LiquidGPT que combina un bloque transformer con capas líquidas.
    
    Puede operar en diferentes modos de integración.
    """
    
    def __init__(
        self,
        config: LiquidGPTConfig,
        block_idx: int,
    ):
        super().__init__()
        
        self.config = config
        self.block_idx = block_idx
        self.hidden_size = config.n_embd
        
        # Determinar si este bloque tiene capa líquida
        self.has_liquid = block_idx in config.liquid_layers_indices
        
        if self.has_liquid:
            # Crear capa líquida según modo de integración
            if config.integration_mode == LiquidIntegrationMode.REPLACE_FFN:
                self.liquid_layer = LiquidFFN(
                    hidden_size=self.hidden_size,
                    config=config.liquid_layer_config,
                    dropout=config.liquid_dropout,
                )
            
            elif config.integration_mode == LiquidIntegrationMode.PARALLEL_FFN:
                self.liquid_layer = LiquidFFN(
                    hidden_size=self.hidden_size,
                    config=config.liquid_layer_config,
                    dropout=config.liquid_dropout,
                )
                self.fusion = LiquidFusionLayer(
                    hidden_size=self.hidden_size,
                    fusion_method=config.fusion_method,
                    dropout=config.liquid_dropout,
                )
            
            elif config.integration_mode == LiquidIntegrationMode.POST_ATTENTION:
                self.liquid_layer = LiquidAttentionEnhancer(
                    hidden_size=self.hidden_size,
                    config=config.liquid_layer_config,
                    num_heads=config.n_head,
                    dropout=config.liquid_dropout,
                )
            
            elif config.integration_mode == LiquidIntegrationMode.POST_BLOCK:
                self.liquid_layer = LiquidSequenceProcessor(
                    input_size=self.hidden_size,
                    output_size=self.hidden_size,
                    config=config.liquid_layer_config,
                    dropout=config.liquid_dropout,
                )
            
            # LayerNorm opcional antes de la capa líquida
            if config.liquid_layernorm:
                self.liquid_ln = nn.LayerNorm(self.hidden_size)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        transformer_block_output: torch.Tensor,
        attention_output: Optional[torch.Tensor] = None,
        liquid_hidden_state: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Forward pass del bloque LiquidGPT.
        
        Args:
            hidden_states: Entrada original al bloque [batch, seq, hidden]
            transformer_block_output: Salida del bloque transformer
            attention_output: Salida del attention (para POST_ATTENTION mode)
            liquid_hidden_state: Estado oculto previo de la capa líquida
            
        Returns:
            Tuple de (salida del bloque, nuevo estado líquido)
        """
        if not self.has_liquid:
            return transformer_block_output, None
        
        # Preparar entrada para capa líquida
        if self.config.liquid_layernorm:
            liquid_input = self.liquid_ln(hidden_states)
        else:
            liquid_input = hidden_states
        
        new_liquid_state = None
        
        # Aplicar según modo de integración
        if self.config.integration_mode == LiquidIntegrationMode.REPLACE_FFN:
            # La capa líquida reemplaza completamente el FFN
            liquid_out, new_liquid_state = self.liquid_layer(
                liquid_input, liquid_hidden_state
            )
            output = liquid_out
            
            if self.config.liquid_residual:
                output = output + hidden_states
        
        elif self.config.integration_mode == LiquidIntegrationMode.PARALLEL_FFN:
            # Capa líquida en paralelo, fusionar resultados
            liquid_out, new_liquid_state = self.liquid_layer(
                liquid_input, liquid_hidden_state
            )
            output = self.fusion(transformer_block_output, liquid_out)
        
        elif self.config.integration_mode == LiquidIntegrationMode.POST_ATTENTION:
            # Mejorar salida de attention
            if attention_output is not None:
                liquid_out, new_liquid_state = self.liquid_layer(
                    attention_output, liquid_hidden_state
                )
                output = transformer_block_output + liquid_out
            else:
                output = transformer_block_output
        
        elif self.config.integration_mode == LiquidIntegrationMode.POST_BLOCK:
            # Procesar salida del bloque completo
            liquid_out, new_liquid_state, _ = self.liquid_layer(
                transformer_block_output, liquid_hidden_state
            )
            output = liquid_out
            
            if self.config.liquid_residual:
                output = output + transformer_block_output
        
        else:
            output = transformer_block_output
        
        return output, new_liquid_state


class LiquidGPT2Model(nn.Module):
    """
    Modelo LiquidGPT2 completo.
    
    Envuelve GPT2Model y añade capas líquidas según la configuración.
    """
    
    def __init__(self, config: LiquidGPTConfig):
        super().__init__()
        
        if not HAS_TRANSFORMERS:
            raise ImportError(
                "transformers library is required. "
                "Install with: pip install transformers"
            )
        
        self.config = config
        
        # Cargar modelo base GPT2
        gpt2_config = GPT2Config(
            vocab_size=config.vocab_size,
            n_positions=config.n_positions,
            n_embd=config.n_embd,
            n_layer=config.n_layer,
            n_head=config.n_head,
        )
        self.transformer = GPT2Model(gpt2_config)
        
        # Congelar modelo base si se especifica
        if config.freeze_base_model:
            for param in self.transformer.parameters():
                param.requires_grad = False
        
        # Crear bloques líquidos
        self.liquid_blocks = nn.ModuleList([
            LiquidGPTBlock(config, i) for i in range(config.n_layer)
        ])
        
        # Capa líquida final (si FINAL_ONLY mode)
        if config.integration_mode == LiquidIntegrationMode.FINAL_ONLY:
            self.final_liquid = LiquidSequenceProcessor(
                input_size=config.n_embd,
                output_size=config.n_embd,
                config=config.liquid_layer_config,
                bidirectional=False,
                dropout=config.liquid_dropout,
            )
            self.final_fusion = LiquidFusionLayer(
                hidden_size=config.n_embd,
                fusion_method=config.fusion_method,
                dropout=config.liquid_dropout,
            )
        
        # Inicialización de estado líquido aprendido (si se especifica)
        if config.liquid_state_initialization == "learned":
            self.init_liquid_state = nn.Parameter(
                torch.zeros(1, config.liquid_layer_config.units)
            )
        
        # Congelar capas líquidas si se especifica
        if config.freeze_liquid_layers:
            for block in self.liquid_blocks:
                if block.has_liquid:
                    for param in block.liquid_layer.parameters():
                        param.requires_grad = False
    
    def _init_liquid_states(
        self,
        batch_size: int,
        device: torch.device,
    ) -> List[Optional[torch.Tensor]]:
        """Inicializa los estados ocultos de las capas líquidas."""
        states = []
        
        for i in range(self.config.n_layer):
            if i in self.config.liquid_layers_indices:
                if self.config.liquid_state_initialization == "learned":
                    state = self.init_liquid_state.expand(batch_size, -1)
                else:
                    state = None  # Se inicializará como zeros en la capa
                states.append(state)
            else:
                states.append(None)
        
        return states
    
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Tuple] = None,
        liquid_hidden_states: Optional[List[torch.Tensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, LiquidGPTOutput]:
        """
        Forward pass del modelo LiquidGPT2.
        
        Args:
            input_ids: IDs de tokens de entrada
            attention_mask: Máscara de atención
            position_ids: IDs de posición
            past_key_values: Estados pasados para generación
            liquid_hidden_states: Estados líquidos previos
            inputs_embeds: Embeddings de entrada (alternativa a input_ids)
            use_cache: Si usar caché para generación
            output_attentions: Si devolver pesos de atención
            output_hidden_states: Si devolver estados ocultos intermedios
            return_dict: Si devolver un objeto o tupla
            
        Returns:
            LiquidGPTOutput o tupla con salidas del modelo
        """
        return_dict = return_dict if return_dict is not None else True
        
        # Obtener batch_size y device
        if input_ids is not None:
            batch_size = input_ids.shape[0]
            device = input_ids.device
        else:
            batch_size = inputs_embeds.shape[0]
            device = inputs_embeds.device
        
        # Inicializar estados líquidos si no se proporcionan
        if liquid_hidden_states is None:
            liquid_hidden_states = self._init_liquid_states(batch_size, device)
        
        # Forward a través del transformer base
        # Necesitamos acceder a las salidas intermedias
        transformer_outputs = self.transformer(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=True,  # Siempre necesitamos los estados intermedios
            return_dict=True,
        )
        
        # Procesar cada capa con su bloque líquido correspondiente
        hidden_states = transformer_outputs.hidden_states
        new_liquid_states = []
        
        # El último hidden_state es la salida final
        current_output = transformer_outputs.last_hidden_state
        
        # Aplicar bloques líquidos
        for i, (liquid_block, layer_hidden) in enumerate(
            zip(self.liquid_blocks, hidden_states[1:])  # Skip embedding layer
        ):
            if liquid_block.has_liquid:
                # Obtener salida de attention si es necesario
                attention_out = None
                if (self.config.integration_mode == LiquidIntegrationMode.POST_ATTENTION
                    and transformer_outputs.attentions is not None):
                    attention_out = transformer_outputs.attentions[i]
                
                current_output, new_state = liquid_block(
                    hidden_states=hidden_states[i],  # Entrada al bloque
                    transformer_block_output=layer_hidden,
                    attention_output=attention_out,
                    liquid_hidden_state=liquid_hidden_states[i],
                )
                new_liquid_states.append(new_state)
            else:
                current_output = layer_hidden
                new_liquid_states.append(None)
        
        # Aplicar capa líquida final si es FINAL_ONLY mode
        if self.config.integration_mode == LiquidIntegrationMode.FINAL_ONLY:
            final_state = liquid_hidden_states[-1] if liquid_hidden_states else None
            liquid_out, final_h, _ = self.final_liquid(current_output, final_state)
            current_output = self.final_fusion(current_output, liquid_out)
            new_liquid_states.append(final_h)
        
        if not return_dict:
            return (
                current_output,
                new_liquid_states,
                transformer_outputs.past_key_values,
                transformer_outputs.hidden_states if output_hidden_states else None,
                transformer_outputs.attentions if output_attentions else None,
            )
        
        return LiquidGPTOutput(
            last_hidden_state=current_output,
            liquid_hidden_states=new_liquid_states,
            past_key_values=transformer_outputs.past_key_values,
            hidden_states=transformer_outputs.hidden_states if output_hidden_states else None,
            attentions=transformer_outputs.attentions if output_attentions else None,
        )


class LiquidGPT2LMHeadModel(nn.Module):
    """
    Modelo LiquidGPT2 con cabeza de Language Modeling.
    
    Puede usarse para generación de texto y fine-tuning.
    """
    
    def __init__(self, config: LiquidGPTConfig):
        super().__init__()
        
        self.config = config
        
        # Modelo base
        self.liquid_gpt = LiquidGPT2Model(config)
        
        # Cabeza de LM
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        
        # Compartir pesos con embeddings (tie weights)
        self.lm_head.weight = self.liquid_gpt.transformer.wte.weight
    
    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.FloatTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Tuple] = None,
        liquid_hidden_states: Optional[List[torch.Tensor]] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
    ) -> Union[Tuple, LiquidCausalLMOutput]:
        """
        Forward pass con cálculo opcional de pérdida.
        
        Args:
            input_ids: IDs de tokens de entrada
            attention_mask: Máscara de atención
            labels: Labels para calcular pérdida de LM
            ... otros argumentos igual que LiquidGPT2Model
            
        Returns:
            LiquidCausalLMOutput o tupla con salidas
        """
        return_dict = return_dict if return_dict is not None else True
        
        # Forward del modelo base
        outputs = self.liquid_gpt(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            liquid_hidden_states=liquid_hidden_states,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
        )
        
        hidden_states = outputs.last_hidden_state
        
        # Calcular logits
        logits = self.lm_head(hidden_states)
        
        # Calcular pérdida si se proporcionan labels
        loss = None
        if labels is not None:
            # Shift para predicción del siguiente token
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
        
        if not return_dict:
            output = (logits,) + (outputs.liquid_hidden_states,)
            return ((loss,) + output) if loss is not None else output
        
        return LiquidCausalLMOutput(
            loss=loss,
            logits=logits,
            liquid_hidden_states=outputs.liquid_hidden_states,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
    
    def generate(
        self,
        input_ids: torch.LongTensor,
        max_length: int = 100,
        temperature: float = 1.0,
        top_k: int = 50,
        top_p: float = 0.95,
        do_sample: bool = True,
        pad_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        **kwargs,
    ) -> torch.LongTensor:
        """
        Genera texto de forma autoregresiva.
        
        Args:
            input_ids: Tokens de entrada/prompt
            max_length: Longitud máxima a generar
            temperature: Temperatura para sampling
            top_k: K para top-k sampling
            top_p: P para nucleus sampling
            do_sample: Si hacer sampling o greedy
            pad_token_id: ID del token de padding
            eos_token_id: ID del token de fin de secuencia
            
        Returns:
            Tensor con tokens generados
        """
        self.eval()
        
        batch_size = input_ids.shape[0]
        device = input_ids.device
        
        # Inicializar estados
        liquid_states = None
        past_key_values = None
        
        generated = input_ids.clone()
        
        with torch.no_grad():
            for _ in range(max_length - input_ids.shape[1]):
                # Forward pass
                outputs = self.forward(
                    input_ids=generated if past_key_values is None else generated[:, -1:],
                    past_key_values=past_key_values,
                    liquid_hidden_states=liquid_states,
                    use_cache=True,
                    return_dict=True,
                )
                
                # Actualizar estados
                liquid_states = outputs.liquid_hidden_states
                past_key_values = outputs.past_key_values
                
                # Obtener logits del último token
                next_token_logits = outputs.logits[:, -1, :]
                
                # Aplicar temperatura
                if temperature != 1.0:
                    next_token_logits = next_token_logits / temperature
                
                if do_sample:
                    # Top-k filtering
                    if top_k > 0:
                        indices_to_remove = next_token_logits < torch.topk(
                            next_token_logits, top_k
                        )[0][..., -1, None]
                        next_token_logits[indices_to_remove] = float('-inf')
                    
                    # Top-p (nucleus) filtering
                    if top_p < 1.0:
                        sorted_logits, sorted_indices = torch.sort(
                            next_token_logits, descending=True
                        )
                        cumulative_probs = torch.cumsum(
                            F.softmax(sorted_logits, dim=-1), dim=-1
                        )
                        
                        sorted_indices_to_remove = cumulative_probs > top_p
                        sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                        sorted_indices_to_remove[..., 0] = 0
                        
                        indices_to_remove = sorted_indices_to_remove.scatter(
                            1, sorted_indices, sorted_indices_to_remove
                        )
                        next_token_logits[indices_to_remove] = float('-inf')
                    
                    # Sample
                    probs = F.softmax(next_token_logits, dim=-1)
                    next_token = torch.multinomial(probs, num_samples=1)
                else:
                    # Greedy
                    next_token = torch.argmax(next_token_logits, dim=-1, keepdim=True)
                
                # Concatenar token generado
                generated = torch.cat([generated, next_token], dim=-1)
                
                # Verificar fin de secuencia
                if eos_token_id is not None and (next_token == eos_token_id).all():
                    break
        
        return generated
    
    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        config: Optional[LiquidGPTConfig] = None,
        **kwargs,
    ) -> "LiquidGPT2LMHeadModel":
        """
        Carga un modelo preentrenado y añade capas líquidas.
        
        Args:
            model_name_or_path: Nombre o ruta del modelo GPT2
            config: Configuración LiquidGPT (usa defaults si no se proporciona)
            **kwargs: Argumentos adicionales para la configuración
            
        Returns:
            Modelo LiquidGPT2LMHeadModel inicializado
        """
        if config is None:
            config = LiquidGPTConfig.from_pretrained(model_name_or_path, **kwargs)
        
        # Crear modelo
        model = cls(config)
        
        # Cargar pesos preentrenados del transformer
        pretrained = GPT2LMHeadModel.from_pretrained(model_name_or_path)
        
        # Copiar pesos del transformer
        model.liquid_gpt.transformer.load_state_dict(
            pretrained.transformer.state_dict()
        )
        
        # Copiar pesos de la cabeza LM
        model.lm_head.load_state_dict(pretrained.lm_head.state_dict())
        
        return model
    
    def save_pretrained(self, save_directory: str):
        """
        Guarda el modelo y su configuración.
        
        Args:
            save_directory: Directorio donde guardar
        """
        import os
        import json
        
        os.makedirs(save_directory, exist_ok=True)
        
        # Guardar configuración
        config_path = os.path.join(save_directory, "liquid_gpt_config.json")
        with open(config_path, 'w') as f:
            json.dump(self.config.to_dict(), f, indent=2)
        
        # Guardar pesos
        model_path = os.path.join(save_directory, "liquid_gpt_model.pt")
        torch.save(self.state_dict(), model_path)
    
    def get_num_params(self, trainable_only: bool = False) -> Dict[str, int]:
        """
        Cuenta parámetros del modelo.
        
        Args:
            trainable_only: Si contar solo parámetros entrenables
            
        Returns:
            Diccionario con conteos de parámetros
        """
        def count_params(module: nn.Module) -> int:
            if trainable_only:
                return sum(p.numel() for p in module.parameters() if p.requires_grad)
            return sum(p.numel() for p in module.parameters())
        
        total = count_params(self)
        transformer = count_params(self.liquid_gpt.transformer)
        
        liquid = 0
        for block in self.liquid_gpt.liquid_blocks:
            if block.has_liquid:
                liquid += count_params(block.liquid_layer)
        
        return {
            "total": total,
            "transformer": transformer,
            "liquid_layers": liquid,
            "lm_head": count_params(self.lm_head),
            "other": total - transformer - liquid - count_params(self.lm_head),
        }

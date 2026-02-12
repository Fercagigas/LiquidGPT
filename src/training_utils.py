"""
Utilidades de entrenamiento para modelos LiquidGPT.

Proporciona funciones y clases para entrenar, evaluar y hacer fine-tuning
de modelos LiquidGPT de forma eficiente.
"""

import os
import json
import logging
from typing import Optional, Dict, List, Callable, Union, Any
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.optim.lr_scheduler import (
    CosineAnnealingLR,
    LinearLR,
    SequentialLR,
)

try:
    from tqdm import tqdm
    HAS_TQDM = True
except ImportError:
    HAS_TQDM = False

try:
    from .config import LiquidGPTConfig
    from .liquid_gpt_model import LiquidGPT2LMHeadModel
except ImportError:
    from config import LiquidGPTConfig
    from liquid_gpt_model import LiquidGPT2LMHeadModel

logger = logging.getLogger(__name__)


@dataclass
class TrainingConfig:
    """Configuración de entrenamiento para LiquidGPT."""
    
    # Directorio de salida
    output_dir: str = "./liquid_gpt_output"
    
    # Hiperparámetros básicos
    learning_rate: float = 5e-5
    weight_decay: float = 0.01
    num_epochs: int = 3
    batch_size: int = 8
    gradient_accumulation_steps: int = 1
    max_grad_norm: float = 1.0
    
    # Learning rate schedule
    lr_scheduler_type: str = "cosine"  # "cosine", "linear", "constant"
    warmup_steps: int = 100
    warmup_ratio: float = 0.1
    
    # Learning rates diferentes para componentes
    transformer_lr: Optional[float] = None  # Si None, usa learning_rate
    liquid_lr: Optional[float] = None       # Si None, usa learning_rate
    
    # Evaluación y guardado
    eval_steps: int = 500
    save_steps: int = 1000
    save_total_limit: int = 3
    
    # Logging
    logging_steps: int = 100
    log_level: str = "info"
    
    # Mixed precision
    fp16: bool = False
    bf16: bool = False
    
    # Reproducibilidad
    seed: int = 42
    
    # Checkpointing
    resume_from_checkpoint: Optional[str] = None
    gradient_checkpointing: bool = False
    
    def __post_init__(self):
        """Validar y ajustar configuración."""
        if self.transformer_lr is None:
            self.transformer_lr = self.learning_rate
        if self.liquid_lr is None:
            self.liquid_lr = self.learning_rate


class LiquidGPTTrainer:
    """
    Trainer para modelos LiquidGPT.
    
    Maneja el ciclo de entrenamiento completo incluyendo:
    - Optimización con diferentes learning rates para transformer y liquid layers
    - Gradient accumulation y clipping
    - Evaluación periódica
    - Checkpointing
    - Logging
    """
    
    def __init__(
        self,
        model: LiquidGPT2LMHeadModel,
        config: TrainingConfig,
        train_dataset: Optional[Dataset] = None,
        eval_dataset: Optional[Dataset] = None,
        compute_metrics: Optional[Callable] = None,
        data_collator: Optional[Callable] = None,
    ):
        """
        Args:
            model: Modelo LiquidGPT a entrenar
            config: Configuración de entrenamiento
            train_dataset: Dataset de entrenamiento
            eval_dataset: Dataset de evaluación (opcional)
            compute_metrics: Función para calcular métricas (opcional)
            data_collator: Función para crear batches (opcional)
        """
        self.model = model
        self.config = config
        self.train_dataset = train_dataset
        self.eval_dataset = eval_dataset
        self.compute_metrics = compute_metrics
        self.data_collator = data_collator
        
        # Setup
        self._setup_logging()
        self._setup_device()
        self._setup_optimizer()
        self._setup_scheduler()
        
        # Estado de entrenamiento
        self.global_step = 0
        self.epoch = 0
        self.best_metric = None
        self.training_history: List[Dict] = []
    
    def _setup_logging(self):
        """Configura el sistema de logging."""
        log_level = getattr(logging, self.config.log_level.upper())
        logging.basicConfig(
            level=log_level,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
    
    def _setup_device(self):
        """Detecta y configura el dispositivo de entrenamiento."""
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
            logger.info(f"Using CUDA: {torch.cuda.get_device_name(0)}")
        elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
            self.device = torch.device("mps")
            logger.info("Using Apple MPS")
        else:
            self.device = torch.device("cpu")
            logger.info("Using CPU")
        
        self.model.to(self.device)
    
    def _setup_optimizer(self):
        """
        Configura el optimizador con diferentes learning rates
        para transformer y capas líquidas.
        """
        # Agrupar parámetros
        transformer_params = []
        liquid_params = []
        other_params = []
        
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            
            if "liquid_gpt.transformer" in name:
                transformer_params.append(param)
            elif "liquid" in name.lower():
                liquid_params.append(param)
            else:
                other_params.append(param)
        
        # Crear grupos de parámetros
        param_groups = []
        
        if transformer_params:
            param_groups.append({
                "params": transformer_params,
                "lr": self.config.transformer_lr,
                "weight_decay": self.config.weight_decay,
                "name": "transformer",
            })
        
        if liquid_params:
            param_groups.append({
                "params": liquid_params,
                "lr": self.config.liquid_lr,
                "weight_decay": self.config.weight_decay,
                "name": "liquid",
            })
        
        if other_params:
            param_groups.append({
                "params": other_params,
                "lr": self.config.learning_rate,
                "weight_decay": self.config.weight_decay,
                "name": "other",
            })
        
        self.optimizer = AdamW(
            param_groups,
            betas=(0.9, 0.999),
            eps=1e-8,
        )
        
        logger.info(f"Optimizer groups: {[g['name'] for g in param_groups]}")
    
    def _setup_scheduler(self):
        """Configura el learning rate scheduler."""
        if self.train_dataset is None:
            return
        
        # Calcular pasos totales
        num_training_steps = (
            len(self.train_dataset) // self.config.batch_size
        ) * self.config.num_epochs // self.config.gradient_accumulation_steps
        
        # Warmup steps
        warmup_steps = self.config.warmup_steps
        if warmup_steps == 0 and self.config.warmup_ratio > 0:
            warmup_steps = int(num_training_steps * self.config.warmup_ratio)
        
        # Crear scheduler
        if self.config.lr_scheduler_type == "cosine":
            warmup_scheduler = LinearLR(
                self.optimizer,
                start_factor=0.1,
                end_factor=1.0,
                total_iters=warmup_steps,
            )
            main_scheduler = CosineAnnealingLR(
                self.optimizer,
                T_max=num_training_steps - warmup_steps,
            )
            self.scheduler = SequentialLR(
                self.optimizer,
                schedulers=[warmup_scheduler, main_scheduler],
                milestones=[warmup_steps],
            )
        
        elif self.config.lr_scheduler_type == "linear":
            warmup_scheduler = LinearLR(
                self.optimizer,
                start_factor=0.1,
                end_factor=1.0,
                total_iters=warmup_steps,
            )
            decay_scheduler = LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=0.0,
                total_iters=num_training_steps - warmup_steps,
            )
            self.scheduler = SequentialLR(
                self.optimizer,
                schedulers=[warmup_scheduler, decay_scheduler],
                milestones=[warmup_steps],
            )
        
        else:  # constant
            self.scheduler = LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=1.0,
                total_iters=num_training_steps,
            )
        
        logger.info(f"Scheduler: {self.config.lr_scheduler_type}, "
                   f"warmup_steps: {warmup_steps}, "
                   f"total_steps: {num_training_steps}")
    
    def _create_dataloader(
        self,
        dataset: Dataset,
        shuffle: bool = True,
    ) -> DataLoader:
        """Crea un DataLoader para el dataset."""
        return DataLoader(
            dataset,
            batch_size=self.config.batch_size,
            shuffle=shuffle,
            collate_fn=self.data_collator,
            num_workers=0,  # Evitar problemas de multiprocessing
            pin_memory=True if self.device.type == "cuda" else False,
        )
    
    def train(self) -> Dict[str, Any]:
        """
        Ejecuta el ciclo de entrenamiento completo.
        
        Returns:
            Diccionario con métricas de entrenamiento
        """
        if self.train_dataset is None:
            raise ValueError("No training dataset provided")
        
        train_dataloader = self._create_dataloader(self.train_dataset, shuffle=True)
        
        # Preparar para entrenamiento
        self.model.train()
        total_loss = 0.0
        
        # Progress bar
        if HAS_TQDM:
            progress_bar = tqdm(total=len(train_dataloader) * self.config.num_epochs)
        
        logger.info("***** Running training *****")
        logger.info(f"  Num examples = {len(self.train_dataset)}")
        logger.info(f"  Num epochs = {self.config.num_epochs}")
        logger.info(f"  Batch size = {self.config.batch_size}")
        
        for epoch in range(self.config.num_epochs):
            self.epoch = epoch
            epoch_loss = 0.0
            
            for step, batch in enumerate(train_dataloader):
                # Mover batch a device
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                # Forward pass
                outputs = self.model(**batch)
                loss = outputs.loss
                
                # Normalizar pérdida para gradient accumulation
                loss = loss / self.config.gradient_accumulation_steps
                
                # Backward pass
                loss.backward()
                
                total_loss += loss.item()
                epoch_loss += loss.item()
                
                # Gradient accumulation
                if (step + 1) % self.config.gradient_accumulation_steps == 0:
                    # Gradient clipping
                    if self.config.max_grad_norm > 0:
                        torch.nn.utils.clip_grad_norm_(
                            self.model.parameters(),
                            self.config.max_grad_norm,
                        )
                    
                    # Optimizer step
                    self.optimizer.step()
                    if hasattr(self, 'scheduler'):
                        self.scheduler.step()
                    self.optimizer.zero_grad()
                    
                    self.global_step += 1
                    
                    # Logging
                    if self.global_step % self.config.logging_steps == 0:
                        avg_loss = total_loss / self.global_step
                        current_lr = self.optimizer.param_groups[0]['lr']
                        
                        logger.info(
                            f"Step {self.global_step}: "
                            f"loss={avg_loss:.4f}, lr={current_lr:.2e}"
                        )
                        
                        self.training_history.append({
                            "step": self.global_step,
                            "loss": avg_loss,
                            "lr": current_lr,
                            "epoch": epoch,
                        })
                    
                    # Evaluación
                    if (self.eval_dataset is not None and 
                        self.global_step % self.config.eval_steps == 0):
                        eval_results = self.evaluate()
                        logger.info(f"Eval results: {eval_results}")
                        self.model.train()
                    
                    # Guardar checkpoint
                    if self.global_step % self.config.save_steps == 0:
                        self._save_checkpoint()
                
                if HAS_TQDM:
                    progress_bar.update(1)
                    progress_bar.set_postfix(loss=loss.item())
            
            # Log epoch
            epoch_avg_loss = epoch_loss / len(train_dataloader)
            logger.info(f"Epoch {epoch + 1}/{self.config.num_epochs} - "
                       f"Average loss: {epoch_avg_loss:.4f}")
        
        if HAS_TQDM:
            progress_bar.close()
        
        # Guardar modelo final
        self._save_checkpoint(final=True)
        
        return {
            "final_loss": total_loss / self.global_step,
            "total_steps": self.global_step,
            "epochs": self.config.num_epochs,
        }
    
    def evaluate(self) -> Dict[str, float]:
        """
        Evalúa el modelo en el dataset de evaluación.
        
        Returns:
            Diccionario con métricas de evaluación
        """
        if self.eval_dataset is None:
            return {}
        
        eval_dataloader = self._create_dataloader(self.eval_dataset, shuffle=False)
        
        self.model.eval()
        total_loss = 0.0
        total_samples = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in eval_dataloader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                outputs = self.model(**batch)
                loss = outputs.loss
                
                total_loss += loss.item() * batch['input_ids'].size(0)
                total_samples += batch['input_ids'].size(0)
                
                # Guardar predicciones si hay función de métricas
                if self.compute_metrics is not None:
                    predictions = outputs.logits.argmax(dim=-1)
                    all_predictions.extend(predictions.cpu().tolist())
                    if 'labels' in batch:
                        all_labels.extend(batch['labels'].cpu().tolist())
        
        avg_loss = total_loss / total_samples
        perplexity = torch.exp(torch.tensor(avg_loss)).item()
        
        results = {
            "eval_loss": avg_loss,
            "perplexity": perplexity,
        }
        
        # Calcular métricas adicionales
        if self.compute_metrics is not None and all_labels:
            custom_metrics = self.compute_metrics(all_predictions, all_labels)
            results.update(custom_metrics)
        
        return results
    
    def _save_checkpoint(self, final: bool = False):
        """Guarda un checkpoint del modelo."""
        os.makedirs(self.config.output_dir, exist_ok=True)
        
        if final:
            checkpoint_dir = os.path.join(self.config.output_dir, "final")
        else:
            checkpoint_dir = os.path.join(
                self.config.output_dir,
                f"checkpoint-{self.global_step}"
            )
        
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Guardar modelo
        self.model.save_pretrained(checkpoint_dir)
        
        # Guardar estado del entrenador
        trainer_state = {
            "global_step": self.global_step,
            "epoch": self.epoch,
            "best_metric": self.best_metric,
            "training_history": self.training_history,
        }
        
        state_path = os.path.join(checkpoint_dir, "trainer_state.json")
        with open(state_path, 'w') as f:
            json.dump(trainer_state, f, indent=2)
        
        # Guardar optimizer y scheduler
        torch.save(
            self.optimizer.state_dict(),
            os.path.join(checkpoint_dir, "optimizer.pt")
        )
        if hasattr(self, 'scheduler'):
            torch.save(
                self.scheduler.state_dict(),
                os.path.join(checkpoint_dir, "scheduler.pt")
            )
        
        logger.info(f"Saved checkpoint to {checkpoint_dir}")
        
        # Limpiar checkpoints antiguos
        self._cleanup_checkpoints()
    
    def _cleanup_checkpoints(self):
        """Elimina checkpoints antiguos excepto los más recientes."""
        if self.config.save_total_limit is None:
            return
        
        checkpoints = []
        for item in os.listdir(self.config.output_dir):
            if item.startswith("checkpoint-"):
                step = int(item.split("-")[1])
                checkpoints.append((step, item))
        
        checkpoints.sort(reverse=True)
        
        # Eliminar los más antiguos
        for step, name in checkpoints[self.config.save_total_limit:]:
            checkpoint_path = os.path.join(self.config.output_dir, name)
            if os.path.isdir(checkpoint_path):
                import shutil
                shutil.rmtree(checkpoint_path)
                logger.info(f"Deleted old checkpoint: {name}")


def compute_perplexity(
    model: LiquidGPT2LMHeadModel,
    dataset: Dataset,
    batch_size: int = 8,
    device: Optional[torch.device] = None,
) -> float:
    """
    Calcula la perplexity del modelo en un dataset.
    
    Args:
        model: Modelo a evaluar
        dataset: Dataset de evaluación
        batch_size: Tamaño de batch
        device: Dispositivo a usar
        
    Returns:
        Perplexity del modelo
    """
    if device is None:
        device = next(model.parameters()).device
    
    model.eval()
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    
    total_loss = 0.0
    total_tokens = 0
    
    with torch.no_grad():
        for batch in dataloader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            
            # Contar tokens (excluyendo padding)
            if 'attention_mask' in batch:
                num_tokens = batch['attention_mask'].sum().item()
            else:
                num_tokens = batch['input_ids'].numel()
            
            total_loss += outputs.loss.item() * num_tokens
            total_tokens += num_tokens
    
    avg_loss = total_loss / total_tokens
    perplexity = torch.exp(torch.tensor(avg_loss)).item()
    
    return perplexity


class TextDataset(Dataset):
    """
    Dataset simple para texto tokenizado.
    
    Útil para crear datasets de entrenamiento rápidamente.
    """
    
    def __init__(
        self,
        texts: List[str],
        tokenizer,
        max_length: int = 512,
        truncation: bool = True,
        padding: str = "max_length",
    ):
        """
        Args:
            texts: Lista de textos
            tokenizer: Tokenizador de Hugging Face
            max_length: Longitud máxima de secuencia
            truncation: Si truncar secuencias largas
            padding: Estrategia de padding
        """
        self.encodings = tokenizer(
            texts,
            max_length=max_length,
            truncation=truncation,
            padding=padding,
            return_tensors="pt",
        )
    
    def __len__(self) -> int:
        return len(self.encodings.input_ids)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = {
            key: val[idx] for key, val in self.encodings.items()
        }
        # Para language modeling, labels = input_ids
        item["labels"] = item["input_ids"].clone()
        return item


def create_causal_lm_collator(pad_token_id: int = 0):
    """
    Crea un collator para language modeling causal.
    
    Args:
        pad_token_id: ID del token de padding
        
    Returns:
        Función collator
    """
    def collate_fn(batch: List[Dict]) -> Dict[str, torch.Tensor]:
        input_ids = torch.stack([item["input_ids"] for item in batch])
        attention_mask = torch.stack([item["attention_mask"] for item in batch])
        labels = torch.stack([item["labels"] for item in batch])
        
        # Reemplazar padding en labels con -100 (ignorar en loss)
        labels[labels == pad_token_id] = -100
        
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }
    
    return collate_fn


def freeze_transformer_layers(
    model: LiquidGPT2LMHeadModel,
    num_layers_to_freeze: int,
) -> None:
    """
    Congela las primeras N capas del transformer.
    
    Útil para fine-tuning eficiente donde solo se entrenan
    las últimas capas y las capas líquidas.
    
    Args:
        model: Modelo LiquidGPT
        num_layers_to_freeze: Número de capas a congelar desde el inicio
    """
    # Congelar embeddings
    for param in model.liquid_gpt.transformer.wte.parameters():
        param.requires_grad = False
    for param in model.liquid_gpt.transformer.wpe.parameters():
        param.requires_grad = False
    
    # Congelar capas del transformer
    for i, block in enumerate(model.liquid_gpt.transformer.h):
        if i < num_layers_to_freeze:
            for param in block.parameters():
                param.requires_grad = False
    
    logger.info(f"Froze first {num_layers_to_freeze} transformer layers")


def get_trainable_params_info(model: nn.Module) -> Dict[str, Any]:
    """
    Obtiene información sobre parámetros entrenables del modelo.
    
    Args:
        model: Modelo a analizar
        
    Returns:
        Diccionario con información de parámetros
    """
    total_params = 0
    trainable_params = 0
    param_groups = {}
    
    for name, param in model.named_parameters():
        num_params = param.numel()
        total_params += num_params
        
        if param.requires_grad:
            trainable_params += num_params
        
        # Agrupar por componente
        if "transformer" in name:
            group = "transformer"
        elif "liquid" in name.lower():
            group = "liquid"
        elif "lm_head" in name:
            group = "lm_head"
        else:
            group = "other"
        
        if group not in param_groups:
            param_groups[group] = {"total": 0, "trainable": 0}
        
        param_groups[group]["total"] += num_params
        if param.requires_grad:
            param_groups[group]["trainable"] += num_params
    
    return {
        "total_params": total_params,
        "trainable_params": trainable_params,
        "trainable_percentage": trainable_params / total_params * 100,
        "param_groups": param_groups,
    }

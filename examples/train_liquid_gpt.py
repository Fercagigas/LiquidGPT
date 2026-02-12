#!/usr/bin/env python3
"""
Ejemplo End-to-End: Entrenamiento de LiquidGPT

Este script demuestra el flujo completo para:
1. Configurar un modelo LiquidGPT
2. Preparar datos de entrenamiento
3. Entrenar el modelo
4. Generar texto

Uso:
    python examples/train_liquid_gpt.py --help
    python examples/train_liquid_gpt.py --mode parallel_ffn --epochs 3
    python examples/train_liquid_gpt.py --demo  # Solo demostración rápida
"""

import argparse
import os
import sys
import logging
from pathlib import Path

# Añadir src al path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import torch


def setup_logging(verbose: bool = False):
    """Configura el sistema de logging."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(levelname)s - %(message)s',
        datefmt='%H:%M:%S'
    )


def check_dependencies():
    """Verifica que las dependencias estén instaladas."""
    missing = []
    
    try:
        import torch
    except ImportError:
        missing.append("torch")
    
    try:
        import transformers
    except ImportError:
        missing.append("transformers")
    
    try:
        import ncps
    except ImportError:
        missing.append("ncps")
    
    if missing:
        print(f"❌ Faltan dependencias: {', '.join(missing)}")
        print(f"   Instala con: pip install {' '.join(missing)}")
        sys.exit(1)
    
    print("✅ Todas las dependencias están instaladas")


def get_sample_texts():
    """Devuelve textos de ejemplo para entrenamiento."""
    return [
        "Las redes neuronales líquidas representan un avance significativo en inteligencia artificial.",
        "Los transformers han revolucionado el campo del procesamiento del lenguaje natural.",
        "La combinación de diferentes arquitecturas puede llevar a mejores resultados.",
        "El aprendizaje profundo continúa evolucionando a un ritmo acelerado.",
        "Los modelos de lenguaje grandes tienen aplicaciones en múltiples dominios.",
        "La inteligencia artificial está transformando la manera en que interactuamos con la tecnología.",
        "Las capas líquidas añaden dinámica temporal a los modelos transformer tradicionales.",
        "El entrenamiento eficiente de modelos grandes requiere técnicas de optimización avanzadas.",
        "La arquitectura NCP está inspirada en el sistema nervioso del gusano C. elegans.",
        "Los modelos híbridos combinan lo mejor de diferentes paradigmas de aprendizaje.",
    ]


def demo_mode():
    """Ejecuta una demostración rápida sin entrenamiento."""
    print("\n" + "="*60)
    print("🚀 DEMO: LiquidGPT - Demostración Rápida")
    print("="*60 + "\n")
    
    from config import LiquidGPTConfig, LiquidIntegrationMode
    from liquid_layers import LiquidFFN, LiquidLayerConfig
    
    # Demo 1: Capas líquidas básicas
    print("📌 Demo 1: Capa LiquidFFN")
    print("-" * 40)
    
    config = LiquidLayerConfig(units=128)
    liquid_ffn = LiquidFFN(hidden_size=128, config=config)
    
    x = torch.randn(2, 8, 128)
    output, hidden = liquid_ffn(x)
    
    print(f"   Entrada:  {list(x.shape)}")
    print(f"   Salida:   {list(output.shape)}")
    print(f"   Estado:   {list(hidden.shape)}")
    print(f"   ✅ LiquidFFN funcionando\n")
    
    # Demo 2: Configuración del modelo
    print("📌 Demo 2: Configuraciones disponibles")
    print("-" * 40)
    
    modes = [
        ("PARALLEL_FFN", "Capa líquida en paralelo al MLP"),
        ("REPLACE_FFN", "Reemplaza MLP con capa líquida"),
        ("POST_ATTENTION", "Procesa salida del attention"),
        ("FINAL_ONLY", "Una capa al final del modelo"),
    ]
    
    for mode, desc in modes:
        print(f"   • {mode}: {desc}")
    print()
    
    # Demo 3: Crear modelo pequeño
    print("📌 Demo 3: Crear modelo LiquidGPT")
    print("-" * 40)
    
    from liquid_gpt_model import LiquidGPT2LMHeadModel
    
    config = LiquidGPTConfig(
        n_embd=128,
        n_layer=2,
        n_head=2,
        vocab_size=1000,
        n_positions=64,
        integration_mode=LiquidIntegrationMode.PARALLEL_FFN,
        liquid_layers_indices=[1],
    )
    
    model = LiquidGPT2LMHeadModel(config)
    params = model.get_num_params()
    
    print(f"   Modelo creado:")
    print(f"   • Embedding: {config.n_embd}")
    print(f"   • Capas: {config.n_layer}")
    print(f"   • Modo: {config.integration_mode.value}")
    print(f"   • Params totales: {params['total']:,}")
    print(f"   • Params líquidos: {params['liquid_layers']:,}")
    print(f"   ✅ Modelo listo\n")
    
    # Demo 4: Forward pass
    print("📌 Demo 4: Forward pass")
    print("-" * 40)
    
    input_ids = torch.randint(0, 1000, (2, 16))
    labels = input_ids.clone()
    
    with torch.no_grad():
        outputs = model(input_ids=input_ids, labels=labels)
    
    print(f"   Input:  {list(input_ids.shape)}")
    print(f"   Logits: {list(outputs.logits.shape)}")
    print(f"   Loss:   {outputs.loss.item():.4f}")
    print(f"   ✅ Forward pass exitoso\n")
    
    print("="*60)
    print("✅ DEMO COMPLETADA")
    print("="*60)
    print("\nPara entrenar un modelo real, ejecuta:")
    print("  python examples/train_liquid_gpt.py --epochs 3")
    print()


def train_model(args):
    """Entrena un modelo LiquidGPT."""
    print("\n" + "="*60)
    print("🧠 LiquidGPT - Entrenamiento")
    print("="*60 + "\n")
    
    from transformers import GPT2Tokenizer
    from config import LiquidGPTConfig, LiquidIntegrationMode
    from liquid_gpt_model import LiquidGPT2LMHeadModel
    from training_utils import (
        TrainingConfig, 
        LiquidGPTTrainer, 
        TextDataset,
        create_causal_lm_collator,
        get_trainable_params_info,
    )
    
    # Mapear modo de integración
    mode_map = {
        "parallel_ffn": LiquidIntegrationMode.PARALLEL_FFN,
        "replace_ffn": LiquidIntegrationMode.REPLACE_FFN,
        "post_attention": LiquidIntegrationMode.POST_ATTENTION,
        "post_block": LiquidIntegrationMode.POST_BLOCK,
        "final_only": LiquidIntegrationMode.FINAL_ONLY,
    }
    
    integration_mode = mode_map.get(args.mode, LiquidIntegrationMode.PARALLEL_FFN)
    
    # Configurar dispositivo
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logging.info(f"Usando dispositivo: {device}")
    
    # Configurar modelo
    print("📦 Configurando modelo...")
    
    if args.small:
        # Modelo pequeño para pruebas rápidas
        model_config = LiquidGPTConfig(
            n_embd=256,
            n_layer=4,
            n_head=4,
            vocab_size=50257,
            n_positions=256,
            integration_mode=integration_mode,
            liquid_layers_indices=[2, 3],  # Últimas 2 capas
            fusion_method="gate",
        )
        logging.info("Usando modelo pequeño (4 capas, 256 dim)")
    else:
        # Modelo estándar basado en GPT-2
        model_config = LiquidGPTConfig(
            base_model="gpt2",
            integration_mode=integration_mode,
            liquid_layers_indices=[6, 7, 8, 9, 10, 11],  # Últimas 6 capas
            fusion_method="gate",
        )
        logging.info("Usando modelo GPT-2 completo (12 capas, 768 dim)")
    
    print(f"   • Modo: {integration_mode.value}")
    print(f"   • Capas líquidas: {model_config.liquid_layers_indices}")
    
    # Crear modelo
    print("\n🔨 Creando modelo...")
    model = LiquidGPT2LMHeadModel(model_config)
    model = model.to(device)
    
    params = model.get_num_params()
    print(f"   • Parámetros totales: {params['total']:,}")
    print(f"   • Parámetros líquidos: {params['liquid_layers']:,}")
    print(f"   • Porcentaje líquido: {params['liquid_layers']/params['total']*100:.1f}%")
    
    # Cargar tokenizer
    print("\n📝 Cargando tokenizer...")
    tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
    tokenizer.pad_token = tokenizer.eos_token
    print(f"   • Vocabulario: {tokenizer.vocab_size:,} tokens")
    
    # Preparar datos
    print("\n📊 Preparando datos...")
    texts = get_sample_texts()
    
    # Duplicar textos si hay pocos para tener más ejemplos
    if len(texts) < 20:
        texts = texts * 5
    
    dataset = TextDataset(
        texts=texts,
        tokenizer=tokenizer,
        max_length=args.max_length,
    )
    print(f"   • Ejemplos: {len(dataset)}")
    print(f"   • Max length: {args.max_length}")
    
    # Configurar entrenamiento
    print("\n⚙️ Configurando entrenamiento...")
    training_config = TrainingConfig(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        transformer_lr=args.lr * 0.1,  # LR más bajo para transformer
        liquid_lr=args.lr,              # LR completo para capas líquidas
        num_epochs=args.epochs,
        batch_size=args.batch_size,
        warmup_steps=10,
        logging_steps=5,
        save_steps=50,
        max_grad_norm=1.0,
    )
    
    print(f"   • Epochs: {training_config.num_epochs}")
    print(f"   • Batch size: {training_config.batch_size}")
    print(f"   • LR transformer: {training_config.transformer_lr}")
    print(f"   • LR liquid: {training_config.liquid_lr}")
    
    # Crear trainer
    trainer = LiquidGPTTrainer(
        model=model,
        config=training_config,
        train_dataset=dataset,
        data_collator=create_causal_lm_collator(tokenizer.pad_token_id),
    )
    
    # Mostrar info de parámetros entrenables
    params_info = get_trainable_params_info(model)
    print(f"\n   • Parámetros entrenables: {params_info['trainable_params']:,}")
    print(f"   • Porcentaje entrenable: {params_info['trainable_percentage']:.1f}%")
    
    # Entrenar
    print("\n" + "="*60)
    print("🏋️ INICIANDO ENTRENAMIENTO")
    print("="*60 + "\n")
    
    results = trainer.train()
    
    print("\n" + "="*60)
    print("✅ ENTRENAMIENTO COMPLETADO")
    print("="*60)
    print(f"   • Loss final: {results['final_loss']:.4f}")
    print(f"   • Steps totales: {results['total_steps']}")
    print(f"   • Modelo guardado en: {args.output_dir}")
    
    # Generar texto de ejemplo
    if args.generate:
        print("\n" + "="*60)
        print("📝 GENERACIÓN DE TEXTO")
        print("="*60 + "\n")
        
        prompts = [
            "La inteligencia artificial",
            "Las redes neuronales líquidas",
        ]
        
        model.eval()
        for prompt in prompts:
            print(f"Prompt: {prompt}")
            
            inputs = tokenizer(prompt, return_tensors="pt").to(device)
            
            with torch.no_grad():
                outputs = model.generate(
                    input_ids=inputs["input_ids"],
                    max_length=50,
                    temperature=0.8,
                    top_p=0.9,
                    do_sample=True,
                    pad_token_id=tokenizer.pad_token_id,
                )
            
            generated = tokenizer.decode(outputs[0], skip_special_tokens=True)
            print(f"Generado: {generated}\n")
    
    print("\n🎉 ¡Proceso completado!")
    return model


def main():
    parser = argparse.ArgumentParser(
        description="Entrenar un modelo LiquidGPT",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:
  python train_liquid_gpt.py --demo              # Demo rápida
  python train_liquid_gpt.py --epochs 3          # Entrenar 3 epochs
  python train_liquid_gpt.py --mode replace_ffn  # Usar modo REPLACE_FFN
  python train_liquid_gpt.py --small --epochs 5  # Modelo pequeño
        """
    )
    
    parser.add_argument(
        "--demo", 
        action="store_true",
        help="Ejecutar demostración rápida sin entrenamiento"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="parallel_ffn",
        choices=["parallel_ffn", "replace_ffn", "post_attention", "post_block", "final_only"],
        help="Modo de integración de capas líquidas"
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Número de epochs de entrenamiento"
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=4,
        help="Tamaño del batch"
    )
    parser.add_argument(
        "--lr",
        type=float,
        default=5e-4,
        help="Learning rate base"
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=64,
        help="Longitud máxima de secuencia"
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./liquid_gpt_output",
        help="Directorio de salida para checkpoints"
    )
    parser.add_argument(
        "--small",
        action="store_true",
        help="Usar modelo pequeño para pruebas rápidas"
    )
    parser.add_argument(
        "--generate",
        action="store_true",
        default=True,
        help="Generar texto después del entrenamiento"
    )
    parser.add_argument(
        "--no-generate",
        action="store_false",
        dest="generate",
        help="No generar texto después del entrenamiento"
    )
    parser.add_argument(
        "--verbose", "-v",
        action="store_true",
        help="Mostrar más información de debug"
    )
    
    args = parser.parse_args()
    
    setup_logging(args.verbose)
    check_dependencies()
    
    if args.demo:
        demo_mode()
    else:
        train_model(args)


if __name__ == "__main__":
    main()

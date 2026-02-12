# 🧠 LiquidGPT

**Integración de Redes Neuronales Líquidas con GPT**

[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

LiquidGPT es un framework que combina la arquitectura Transformer de GPT con capas neuronales líquidas (LTC/CfC) para crear modelos híbridos con capacidades de procesamiento temporal mejoradas.

## 🌟 Características

- **Múltiples modos de integración**: REPLACE_FFN, PARALLEL_FFN, POST_ATTENTION, POST_BLOCK, FINAL_ONLY
- **Soporte para CfC y LTC**: Closed-form Continuous-time y Liquid Time-Constant
- **Wiring configurables**: Fully Connected, AutoNCP, Custom NCP
- **Entrenamiento diferenciado**: Learning rates distintos para transformer y capas líquidas
- **Compatible con Hugging Face**: Carga modelos GPT-2 preentrenados
- **Script E2E incluido**: Ejemplo completo de entrenamiento listo para usar

## 📦 Instalación

### Opción 1: Instalación como paquete (recomendado)

```bash
git clone https://github.com/username/LiquidGPT.git
cd LiquidGPT
pip install -e .
```

### Opción 2: Instalación de dependencias directamente

```bash
pip install torch transformers ncps numpy tqdm
```

## 🚀 Inicio Rápido

### Demo rápida

```bash
cd LiquidGPT
python examples/train_liquid_gpt.py --demo
```

### Entrenamiento básico

```bash
python examples/train_liquid_gpt.py --epochs 3 --mode parallel_ffn
```

### Uso en código

```python
from src.config import LiquidGPTConfig, LiquidIntegrationMode
from src.liquid_gpt_model import LiquidGPT2LMHeadModel

# Crear configuración
config = LiquidGPTConfig(
    base_model="gpt2",
    integration_mode=LiquidIntegrationMode.PARALLEL_FFN,
    liquid_layers_indices=[6, 7, 8, 9, 10, 11],  # Últimas 6 capas
    fusion_method="gate",
)

# Crear modelo
model = LiquidGPT2LMHeadModel(config)

# Ver parámetros
params = model.get_num_params()
print(f"Total: {params['total']:,}")
print(f"Liquid layers: {params['liquid_layers']:,}")
```

## 📁 Estructura del Proyecto

```
LiquidGPT/
├── src/                          # Código fuente principal
│   ├── __init__.py               # Exports del paquete
│   ├── config.py                 # Configuraciones del modelo
│   ├── liquid_layers.py          # Implementación de capas líquidas
│   ├── liquid_gpt_model.py       # Modelo híbrido LiquidGPT
│   └── training_utils.py         # Utilidades de entrenamiento
├── examples/                     # Ejemplos de uso
│   └── train_liquid_gpt.py       # Script E2E de entrenamiento
├── notebooks/                    # Notebooks interactivos
│   └── LiquidGPT_Tutorial.ipynb  # Tutorial completo
├── cot_prompt_lib/               # Prompts para evaluación
│   └── initial_prompt.txt
├── Fer_evaluate_from_local.py    # Script de evaluación MMLU-Pro
├── pyproject.toml                # Configuración del paquete
├── requirements.txt              # Dependencias
└── README.md
```

## 🔧 Modos de Integración

| Modo | Descripción | Uso recomendado |
|------|-------------|-----------------|
| `PARALLEL_FFN` | Capa líquida en paralelo al MLP, fusionados | **Default**, balance rendimiento/coste |
| `REPLACE_FFN` | Reemplaza el MLP con capa líquida | Modelos más compactos |
| `POST_ATTENTION` | Procesa salida del attention | Mejorar captura de dependencias |
| `POST_BLOCK` | Después de cada bloque transformer | Máxima expresividad |
| `FINAL_ONLY` | Una capa al final del modelo | Mínimo overhead |

## 📊 Entrenamiento

### Con el script de ejemplo

```bash
# Modelo pequeño para pruebas rápidas
python examples/train_liquid_gpt.py --small --epochs 5

# Modelo completo con configuración personalizada
python examples/train_liquid_gpt.py \
    --mode replace_ffn \
    --epochs 10 \
    --batch-size 8 \
    --lr 1e-4 \
    --output-dir ./my_model
```

### Programáticamente

```python
from src.training_utils import TrainingConfig, LiquidGPTTrainer

# Configuración con learning rates diferenciados
training_config = TrainingConfig(
    output_dir="./output",
    learning_rate=5e-5,
    transformer_lr=1e-5,  # LR bajo para pesos preentrenados
    liquid_lr=5e-4,       # LR alto para capas nuevas
    num_epochs=3,
    batch_size=8,
)

# Entrenar
trainer = LiquidGPTTrainer(
    model=model,
    config=training_config,
    train_dataset=dataset,
)
results = trainer.train()
```

## 🧪 Opciones del CLI

```
python examples/train_liquid_gpt.py --help

Opciones:
  --demo                Ejecutar demo rápida sin entrenamiento
  --mode MODE           Modo de integración (parallel_ffn, replace_ffn, etc.)
  --epochs N            Número de epochs
  --batch-size N        Tamaño del batch
  --lr RATE             Learning rate base
  --max-length N        Longitud máxima de secuencia
  --output-dir PATH     Directorio de salida
  --small               Usar modelo pequeño para pruebas
  --generate/--no-generate  Generar texto después del entrenamiento
  --verbose, -v         Mostrar más información
```

## 📚 Referencias

- [Neural Circuit Policies (NCP)](https://github.com/mlech26l/ncps)
- [Liquid Time-constant Networks](https://arxiv.org/abs/2006.04439)
- [Closed-form Continuous-time Neural Networks](https://arxiv.org/abs/2106.13898)
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762)

## 🤝 Contribuir

Las contribuciones son bienvenidas. Por favor:

1. Fork el repositorio
2. Crea una rama para tu feature (`git checkout -b feature/nueva-funcionalidad`)
3. Commit tus cambios (`git commit -am 'Añadir nueva funcionalidad'`)
4. Push a la rama (`git push origin feature/nueva-funcionalidad`)
5. Abre un Pull Request

## 📄 Licencia

MIT License - ver [LICENSE](LICENSE) para más detalles.
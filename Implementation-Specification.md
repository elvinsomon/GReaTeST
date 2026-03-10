# MambaGReaT — Especificación de Implementación

## Objetivo

Modificar el paquete `be-great` (clonado de `https://github.com/tabularis-ai/be_great`) para soportar modelos **Mamba (State Space Models)** como backbone, además de los Transformers existentes. El resultado debe ser un paquete Python instalable localmente via `pip install -e .` y utilizable desde cualquier otro proyecto.

---

## Prerequisitos

```bash
# 1. Clonar el repositorio
git clone https://github.com/tabularis-ai/be_great.git
cd be_great

# 2. Instalar en modo editable
pip install -e ".[lora]"

# 3. Dependencias adicionales para Mamba (opcionales, para kernels CUDA optimizados)
pip install causal-conv1d>=1.2.0
pip install mamba-ssm
```

> **Nota:** Los kernels CUDA (`mamba-ssm`, `causal-conv1d`) son opcionales. Sin ellos, HuggingFace usa una implementación Python "eager" más lenta pero funcional. La implementación NO debe requerir estos paquetes obligatoriamente.

---

## Estructura del proyecto (archivos a modificar)

```
be_great/
├── be_great/
│   ├── __init__.py          # SIN CAMBIOS
│   ├── great.py             # CAMBIOS PRINCIPALES (5 modificaciones)
│   ├── great_dataset.py     # SIN CAMBIOS
│   ├── great_trainer.py     # SIN CAMBIOS
│   ├── great_start.py       # SIN CAMBIOS
│   ├── great_utils.py       # SIN CAMBIOS
│   ├── great_constrained.py # SIN CAMBIOS
│   └── metrics/             # SIN CAMBIOS
├── pyproject.toml           # CAMBIOS MENORES (versión + dependencias)
├── requirements.txt         # CAMBIOS MENORES (versión mínima transformers)
└── README.md                # OPCIONAL (documentar soporte Mamba)
```

---

## CAMBIO 1: `pyproject.toml` — Actualizar metadatos y dependencias

### Motivo
Los modelos Mamba requieren `transformers >= 4.39.0` (versión donde se añadió `MambaForCausalLM`). El proyecto actual requiere `>= 4.22.1`.

### Acción
Reemplazar el bloque completo de la sección `[project]` con versiones actualizadas.

### Código — Estado actual (líneas 1-42):
```toml
[build-system]
requires = ["setuptools>=61.0"]
build-backend = "setuptools.build_meta"

[project]
name = "be_great"
version = "0.0.12"
# ... (resto igual)
dependencies = [
    "datasets >= 2.5.2",
    "numpy >= 1.23.1",
    "pandas >= 1.4.4",
    "scikit_learn >= 1.1.1",
    "scipy >= 1.9.0",
    "torch >= 1.10.2",
    "tqdm >= 4.64.1",
    "transformers >= 4.22.1",
    "accelerate >= 0.20.1",
]

[project.optional-dependencies]
lora = ["peft >= 0.14.0"]
```

### Código — Estado deseado:
Aplicar estos cambios específicos:

**1a.** Cambiar `version` de `"0.0.12"` a `"0.1.0-mamba"`:
```toml
version = "0.1.0-mamba"
```

**1b.** Cambiar la dependencia de `transformers` de `>= 4.22.1` a `>= 4.39.0`:
```toml
    "transformers >= 4.39.0",
```

**1c.** Añadir optional-dependency para mamba después de `lora`:
```toml
[project.optional-dependencies]
lora = ["peft >= 0.14.0"]
mamba = ["causal-conv1d >= 1.2.0", "mamba-ssm >= 1.0.1"]
all = ["peft >= 0.14.0", "causal-conv1d >= 1.2.0", "mamba-ssm >= 1.0.1"]
```

**1d.** Actualizar `keywords` para incluir mamba:
```toml
keywords = ["great", "pytorch", "tabular data", "data generation", "transformer", "mamba", "ssm", "language models", "deep learning"]
```

---

## CAMBIO 2: `requirements.txt` — Actualizar versión mínima de transformers

### Código — Estado actual (línea 7):
```
transformers >= 4.22.1
```

### Código — Estado deseado:
```
transformers >= 4.39.0
```

---

## CAMBIO 3: `be_great/great.py` — Modificaciones principales

Este archivo tiene **5 modificaciones independientes**. Cada una se describe con la ubicación exacta en el código, el bloque actual a reemplazar, y el bloque nuevo.

---

### MODIFICACIÓN 3A: Añadir propiedad `_is_mamba` en `__init__()`

#### Ubicación
Archivo `be_great/great.py`, dentro del método `__init__()`, **después de la línea 125** (`self.model = AutoModelForCausalLM.from_pretrained(self.llm)`) y **antes de la línea 127** (`self._lora_config_dict = lora_config or {}`).

#### Bloque actual (líneas 125-152):
```python
        self.model = AutoModelForCausalLM.from_pretrained(self.llm)

        # Store the user-provided LoRA config dict (used for serialization)
        self._lora_config_dict = lora_config or {}

        if self.efficient_finetuning == "lora":
            self._apply_lora(self._lora_config_dict)

        # Set the training hyperparameters
        self.experiment_dir = experiment_dir
        self.epochs = epochs
        self.batch_size = batch_size
        self.train_hyperparameters = {"report_to": report_to, **train_kwargs}

        # Needed for the sampling process
        self.columns = None
        self.num_cols = None
        self.conditional_col = None
        self.conditional_col_dist = None

        # Device management — resolved once, reused everywhere
        self.device = None

        # Store float precision setting
        self.float_precision = float_precision

        # Per-column statistics for constrained sampling
        self.col_stats = None
```

#### Bloque nuevo (reemplaza el bloque anterior completo):
```python
        self.model = AutoModelForCausalLM.from_pretrained(self.llm)

        # Detect if the loaded model is a Mamba SSM (State Space Model)
        self._is_mamba = self._detect_mamba_model()
        if self._is_mamba:
            logging.info("Mamba model detected: %s", self.llm)

        # Store the user-provided LoRA config dict (used for serialization)
        self._lora_config_dict = lora_config or {}

        if self.efficient_finetuning == "lora":
            self._apply_lora(self._lora_config_dict)

        # Set the training hyperparameters
        self.experiment_dir = experiment_dir
        self.epochs = epochs
        self.batch_size = batch_size
        self.train_hyperparameters = {"report_to": report_to, **train_kwargs}

        # Needed for the sampling process
        self.columns = None
        self.num_cols = None
        self.conditional_col = None
        self.conditional_col_dist = None

        # Device management — resolved once, reused everywhere
        self.device = None

        # Store float precision setting
        self.float_precision = float_precision

        # Per-column statistics for constrained sampling
        self.col_stats = None
```

---

### MODIFICACIÓN 3B: Añadir métodos `_detect_mamba_model()` y `_build_generate_kwargs()`

#### Ubicación
Archivo `be_great/great.py`, **después de la línea 153** (cierre de `__init__`, antes del comentario `# LoRA helpers`) e **inmediatamente antes de la línea 154** (`# ------------------------------------------------------------------`).

#### Bloque actual (líneas 153-155):
```python
        self.col_stats = None

    # ------------------------------------------------------------------
    # LoRA helpers
```

#### Bloque nuevo (reemplaza el bloque anterior):
```python
        self.col_stats = None

    # ------------------------------------------------------------------
    # Mamba detection helpers
    # ------------------------------------------------------------------

    def _detect_mamba_model(self) -> bool:
        """Detect if the loaded model is a Mamba State Space Model.

        Checks against both Mamba-1 (MambaForCausalLM) and Mamba-2
        (Mamba2ForCausalLM) classes from HuggingFace Transformers.

        Returns:
            True if the model is a Mamba variant, False otherwise.
        """
        mamba_classes = []
        try:
            from transformers import MambaForCausalLM
            mamba_classes.append(MambaForCausalLM)
        except ImportError:
            pass
        try:
            from transformers import Mamba2ForCausalLM
            mamba_classes.append(Mamba2ForCausalLM)
        except ImportError:
            pass

        if not mamba_classes:
            return False

        # If using PEFT, check the underlying base model
        base_model = self.model
        try:
            from peft import PeftModel
            if isinstance(self.model, PeftModel):
                base_model = self.model.get_base_model()
        except ImportError:
            pass

        return isinstance(base_model, tuple(mamba_classes))

    def _build_generate_kwargs(
        self,
        input_ids: torch.Tensor,
        max_length: int,
        temperature: float,
        do_sample: bool = True,
        attention_mask: tp.Optional[torch.Tensor] = None,
        **extra_kwargs,
    ) -> dict:
        """Build keyword arguments for model.generate(), handling Mamba vs Transformer differences.

        Mamba models do not use attention_mask in the same way as Transformers.
        This method conditionally includes attention_mask only for non-Mamba models.

        Args:
            input_ids: Input token IDs tensor.
            max_length: Maximum generation length.
            temperature: Sampling temperature.
            do_sample: Whether to use sampling (vs greedy).
            attention_mask: Optional attention mask (ignored for Mamba models).
            **extra_kwargs: Additional kwargs passed directly to generate().

        Returns:
            Dictionary of keyword arguments for model.generate().
        """
        kwargs = {
            "input_ids": input_ids,
            "max_length": max_length,
            "do_sample": do_sample,
            "temperature": temperature,
            "pad_token_id": self.tokenizer.pad_token_id,
        }

        # Mamba handles padding internally via hidden state zeroing;
        # passing attention_mask is unnecessary and can cause warnings.
        if not self._is_mamba and attention_mask is not None:
            kwargs["attention_mask"] = attention_mask

        kwargs.update(extra_kwargs)
        return kwargs

    # ------------------------------------------------------------------
    # LoRA helpers
```

---

### MODIFICACIÓN 3C: Añadir patrones Mamba en `_detect_target_modules()`

#### Ubicación
Archivo `be_great/great.py`, dentro de `_detect_target_modules()`, en el array `candidate_patterns` (actualmente líneas 172-190).

#### Bloque actual (líneas 170-190):
```python
        # Candidate module-name patterns grouped by architecture family.
        # Order matters: we check from most common to least common.
        candidate_patterns = [
            # LLaMA / Mistral / Mixtral / Gemma / Phi-3 style
            ["q_proj", "v_proj"],
            ["q_proj", "k_proj", "v_proj", "o_proj"],
            # GPT-2 style (fused QKV)
            ["c_attn", "c_proj"],
            ["c_attn"],
            # Falcon style
            ["query_key_value", "dense"],
            ["query_key_value"],
            # GPT-NeoX / Pythia style
            ["query_key_value", "dense"],
            # Bloom style
            ["query_key_value", "dense"],
            # GPT-J style
            ["q_proj", "k_proj", "v_proj", "out_proj"],
            # OPT style
            ["q_proj", "v_proj", "k_proj", "out_proj"],
        ]
```

#### Bloque nuevo (reemplaza el bloque anterior completo):
```python
        # Candidate module-name patterns grouped by architecture family.
        # Order matters: we check from most common to least common.
        candidate_patterns = [
            # Mamba SSM style (selective state space projections)
            ["in_proj", "x_proj", "dt_proj", "out_proj"],
            ["x_proj", "dt_proj", "out_proj"],
            # LLaMA / Mistral / Mixtral / Gemma / Phi-3 style
            ["q_proj", "v_proj"],
            ["q_proj", "k_proj", "v_proj", "o_proj"],
            # GPT-2 style (fused QKV)
            ["c_attn", "c_proj"],
            ["c_attn"],
            # Falcon style
            ["query_key_value", "dense"],
            ["query_key_value"],
            # GPT-NeoX / Pythia style
            ["query_key_value", "dense"],
            # Bloom style
            ["query_key_value", "dense"],
            # GPT-J style
            ["q_proj", "k_proj", "v_proj", "out_proj"],
            # OPT style
            ["q_proj", "v_proj", "k_proj", "out_proj"],
        ]
```

> **Nota:** Los patrones Mamba van PRIMERO porque `out_proj` también existe en algunos Transformers. Al poner `["in_proj", "x_proj", "dt_proj", "out_proj"]` primero (4 módulos específicos de Mamba), se detecta correctamente antes de caer en patrones Transformer que comparten nombres parciales.

---

### MODIFICACIÓN 3D: Refactorizar `_legacy_sample()` para usar `_build_generate_kwargs()`

#### Ubicación
Archivo `be_great/great.py`, dentro de `_legacy_sample()`, el bloque de generación de tokens (actualmente líneas 687-698).

#### Bloque actual (líneas 687-698):
```python
                    # Build attention mask so the model ignores padding tokens
                    attention_mask = (start_tokens != self.tokenizer.pad_token_id).long()

                    # Generate tokens
                    tokens = self.model.generate(
                        input_ids=start_tokens,
                        attention_mask=attention_mask,
                        max_length=max_length,
                        do_sample=True,
                        temperature=temperature,
                        pad_token_id=self.tokenizer.pad_token_id,
                    )
```

#### Bloque nuevo (reemplaza el bloque anterior completo):
```python
                    # Build attention mask so the model ignores padding tokens
                    attention_mask = (start_tokens != self.tokenizer.pad_token_id).long()

                    # Generate tokens (Mamba-aware: skips attention_mask for SSMs)
                    generate_kwargs = self._build_generate_kwargs(
                        input_ids=start_tokens,
                        max_length=max_length,
                        temperature=temperature,
                        attention_mask=attention_mask,
                    )
                    tokens = self.model.generate(**generate_kwargs)
```

---

### MODIFICACIÓN 3E: Refactorizar `great_sample()` para usar `_build_generate_kwargs()`

#### Ubicación
Archivo `be_great/great.py`, dentro de `great_sample()`, el bloque de generación (actualmente líneas 812-822).

#### Bloque actual (líneas 812-822):
```python
            attention_mask = (input_ids != self.tokenizer.pad_token_id).long()

            # Generate tokens
            gen = self.model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=max_length,
                do_sample=True,
                temperature=temperature,
                pad_token_id=self.tokenizer.pad_token_id,
            )
```

#### Bloque nuevo (reemplaza el bloque anterior completo):
```python
            attention_mask = (input_ids != self.tokenizer.pad_token_id).long()

            # Generate tokens (Mamba-aware: skips attention_mask for SSMs)
            generate_kwargs = self._build_generate_kwargs(
                input_ids=input_ids,
                max_length=max_length,
                temperature=temperature,
                attention_mask=attention_mask,
            )
            gen = self.model.generate(**generate_kwargs)
```

---

### MODIFICACIÓN 3F: Forzar float32 para Mamba en `fit()`

#### Ubicación
Archivo `be_great/great.py`, dentro de `fit()`, **después de la línea 310** (`self._update_conditional_information(df, conditional_col)`) y **antes de la línea 312** (`logging.info("Convert data into HuggingFace dataset object...")`).

#### Bloque actual (líneas 310-312):
```python
        self._update_conditional_information(df, conditional_col)

        # Convert DataFrame into HuggingFace dataset object
```

#### Bloque nuevo (reemplaza el bloque anterior completo):
```python
        self._update_conditional_information(df, conditional_col)

        # Mamba SSMs are sensitive to recurrent dynamics and require higher
        # numerical precision.  Disable fp16/bf16 if the user enabled them.
        if self._is_mamba:
            for flag in ("fp16", "bf16"):
                if self.train_hyperparameters.get(flag, False):
                    self.train_hyperparameters[flag] = False
                    logging.warning(
                        "Mamba model detected — %s disabled for numerical stability. "
                        "SSMs require float32 for stable recurrent dynamics.", flag
                    )

        # Convert DataFrame into HuggingFace dataset object
```

---

## CAMBIOS QUE NO SON NECESARIOS (y por qué)

Estos archivos y componentes fueron analizados y **no requieren modificaciones**:

| Componente | Razón |
|---|---|
| `great_dataset.py` | Convierte filas a texto y tokeniza. Completamente agnóstico al modelo. |
| `great_trainer.py` | Wrapper de HuggingFace `Trainer`. Ya soporta `MambaForCausalLM` nativamente. |
| `great_start.py` | Genera start tokens. Solo produce `input_ids`, no interactúa con el modelo. |
| `great_utils.py` | Utilidades de conversión texto↔tabular. Sin dependencia del modelo. |
| `great_constrained.py` | `LogitsProcessor` opera sobre tensores de logits. Agnóstico a la arquitectura. |
| `metrics/` | Métricas de evaluación (ColumnShapes, DCR, etc). Operan sobre DataFrames resultantes. |
| `_guided_sample()` | No usa `attention_mask` explícitamente; pasa `input_ids` directamente a `model.generate()`. No requiere cambios. |
| `save()` / `load_from_dir()` | `_is_mamba` es `bool`, se serializa/deserializa automáticamente via `json.dump`/`json.load` en `self.__dict__`. |
| `__init__.py` | Solo exporta `GReaT` y `metrics`. Sin cambios. |

---

## Instalación y uso desde otro proyecto

### Opción A: Instalación local editable (desarrollo)

Desde el directorio raíz del repositorio clonado y modificado:

```bash
pip install -e .
```

Luego, desde **cualquier otro proyecto Python** en el mismo entorno:

```python
from be_great import GReaT

# Uso con Mamba
model = GReaT(llm="state-spaces/mamba-370m-hf", epochs=50, batch_size=32)
model.fit(data)
synthetic = model.sample(n_samples=100)

# Uso con Transformer (sin cambios en la API)
model = GReaT(llm="distilgpt2", epochs=50, batch_size=32)
model.fit(data)
synthetic = model.sample(n_samples=100)
```

### Opción B: Instalación desde path local (sin modo editable)

```bash
pip install /ruta/al/directorio/be_great
```

### Opción C: Instalación con extras de Mamba

```bash
# Con kernels CUDA optimizados para Mamba
pip install -e ".[mamba]"

# Con todo (LoRA + Mamba CUDA)
pip install -e ".[all]"
```

---

## Modelos Mamba disponibles en HuggingFace

Todos los siguientes modelos funcionan con `GReaT(llm="...")` sin configuración adicional:

| HuggingFace ID | Parámetros | Capas | d_model | Recomendación |
|---|---|---|---|---|
| `state-spaces/mamba-130m-hf` | 130M | 24 | 768 | Prototipado rápido, datasets pequeños |
| `state-spaces/mamba-370m-hf` | 370M | 48 | 1024 | **Comparación directa con GPT-2 355M** |
| `state-spaces/mamba-790m-hf` | 790M | 48 | 1536 | Datasets grandes, muchas features |
| `state-spaces/mamba-1.4b-hf` | 1.4B | 48 | 2048 | Máxima calidad |
| `state-spaces/mamba-2.8b-hf` | 2.8B | 64 | 2560 | Investigación |

---

## Validación post-implementación

Ejecutar los siguientes tests para verificar que la implementación es correcta:

### Test 1: Detección de modelo Mamba

```python
from be_great import GReaT

# Debe detectar como Mamba
model = GReaT(llm="state-spaces/mamba-130m-hf", epochs=1, batch_size=4)
assert model._is_mamba == True, "Mamba model not detected"

# Debe detectar como NO Mamba
model2 = GReaT(llm="distilgpt2", epochs=1, batch_size=4)
assert model2._is_mamba == False, "Transformer incorrectly detected as Mamba"

print("Test 1 PASSED: Mamba detection works correctly")
```

### Test 2: Fit + Sample end-to-end con Mamba

```python
from be_great import GReaT
from sklearn.datasets import load_iris
import pandas as pd

data = load_iris(as_frame=True).frame

model = GReaT(llm="state-spaces/mamba-130m-hf", epochs=5, batch_size=8)
model.fit(data)

synthetic = model.sample(n_samples=10, device="cpu")

assert len(synthetic) == 10, f"Expected 10 samples, got {len(synthetic)}"
assert list(synthetic.columns) == list(data.columns), "Column mismatch"

print("Test 2 PASSED: Mamba fit + sample works end-to-end")
```

### Test 3: fp16 desactivado automáticamente para Mamba

```python
from be_great import GReaT

model = GReaT(llm="state-spaces/mamba-130m-hf", epochs=1, batch_size=4, fp16=True)
# Después de fit(), fp16 debe haberse desactivado
from sklearn.datasets import load_iris
data = load_iris(as_frame=True).frame
model.fit(data)

assert model.train_hyperparameters.get("fp16", False) == False, "fp16 should be disabled for Mamba"
print("Test 3 PASSED: fp16 auto-disabled for Mamba")
```

### Test 4: LoRA con Mamba

```python
from be_great import GReaT
from sklearn.datasets import load_iris

data = load_iris(as_frame=True).frame

model = GReaT(
    llm="state-spaces/mamba-130m-hf",
    epochs=3,
    batch_size=4,
    efficient_finetuning="lora",
)
model.fit(data)

synthetic = model.sample(n_samples=5, device="cpu")
assert len(synthetic) == 5, f"Expected 5 samples, got {len(synthetic)}"

print("Test 4 PASSED: LoRA + Mamba works correctly")
```

### Test 5: Save / Load roundtrip con Mamba

```python
import tempfile, os
from be_great import GReaT
from sklearn.datasets import load_iris

data = load_iris(as_frame=True).frame

model = GReaT(llm="state-spaces/mamba-130m-hf", epochs=2, batch_size=4)
model.fit(data)

with tempfile.TemporaryDirectory() as tmpdir:
    model.save(tmpdir)

    loaded = GReaT.load_from_dir(tmpdir)
    assert loaded._is_mamba == True, "_is_mamba not restored after load"
    assert loaded.llm == "state-spaces/mamba-130m-hf"

    synthetic = loaded.sample(n_samples=5, device="cpu")
    assert len(synthetic) == 5

print("Test 5 PASSED: Save/Load roundtrip preserves Mamba config")
```

### Test 6: Retrocompatibilidad — Transformer sigue funcionando

```python
from be_great import GReaT
from sklearn.datasets import load_iris

data = load_iris(as_frame=True).frame

model = GReaT(llm="distilgpt2", epochs=3, batch_size=8, fp16=True)
model.fit(data)

synthetic = model.sample(n_samples=10, device="cpu")
assert len(synthetic) == 10
assert model._is_mamba == False

print("Test 6 PASSED: Transformer backward compatibility maintained")
```

---

## Resumen de cambios totales

| Archivo | Tipo de cambio | Líneas afectadas | Descripción |
|---|---|---|---|
| `pyproject.toml` | Edición | 7, 28, 21, 34-36 | Versión, dependencia transformers, keywords, extras mamba |
| `requirements.txt` | Edición | 7 | Versión mínima transformers |
| `be_great/great.py` | Inserción | después de 125 | Añadir `_is_mamba` en `__init__()` |
| `be_great/great.py` | Inserción | después de 153 | Nuevos métodos `_detect_mamba_model()` y `_build_generate_kwargs()` |
| `be_great/great.py` | Edición | 170-190 | Añadir patrones Mamba en `_detect_target_modules()` |
| `be_great/great.py` | Edición | 687-698 | Refactorizar `_legacy_sample()` generate call |
| `be_great/great.py` | Edición | 812-822 | Refactorizar `great_sample()` generate call |
| `be_great/great.py` | Inserción | después de 310 | fp16/bf16 auto-disable para Mamba en `fit()` |

**Total: 2 archivos de configuración + 1 archivo de código Python. Cero archivos nuevos.**
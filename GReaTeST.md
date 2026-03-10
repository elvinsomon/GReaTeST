# GReaTeST
**Generating Realistic Tabular data Extended with State-space Technology**

Fork de [`be_great`](https://github.com/tabularis-ai/be_great) con soporte para modelos **Mamba (State Space Models)** como alternativa a los Transformers.

---

## Qué es y qué añade

`be_great` original solo soporta modelos Transformer (GPT-2, LLaMA, etc.) para generación de datos tabulares sintéticos. GReaTeST extiende esto con soporte nativo para modelos **Mamba SSM** de HuggingFace, manteniendo retrocompatibilidad total con la API existente.

### Cambios realizados

| Archivo | Cambio |
|---|---|
| `pyproject.toml` | Versión `0.1.0+mamba`, `transformers >= 4.39.0`, extras `mamba` y `all` |
| `requirements.txt` | `transformers >= 4.39.0` |
| `be_great/great.py` | 6 modificaciones (ver abajo) |

### Modificaciones en `great.py`

1. **`__init__()`** — Detección automática del tipo de modelo (`self._is_mamba`)
2. **`_detect_mamba_model()`** — Nuevo método: detecta `MambaForCausalLM` y `Mamba2ForCausalLM`
3. **`_build_generate_kwargs()`** — Nuevo método: construye kwargs para `model.generate()` omitiendo `attention_mask` para modelos Mamba (que no la necesitan)
4. **`_detect_target_modules()`** — Añadidos patrones LoRA para Mamba: `["in_proj", "x_proj", "dt_proj"]`
5. **`_legacy_sample()` y `great_sample()`** — Refactorizados para usar `_build_generate_kwargs()`
6. **`fit()`** — Desactiva automáticamente `fp16`/`bf16` para modelos Mamba (requieren float32)

### Fixes críticos (descubiertos en testing)

- **LoRA con Mamba**: PEFT 0.18.1 solo acepta `["in_proj", "x_proj", "dt_proj"]` como target modules. `out_proj` y `conv1d` son incompatibles.
- **Versión PEP 440**: El formato correcto es `0.1.0+mamba` (con `+`), no `0.1.0-mamba`.

---

## Instalación

### Requisitos
- Python >= 3.9
- `transformers >= 4.39.0`
- `torch >= 1.10.2`

### Desde el directorio del fork (recomendado para desarrollo)

```bash
cd /ruta/a/GReat-Mamba
pip install -e .
```

### Con soporte LoRA

```bash
pip install -e ".[lora]"
```

### Con kernels CUDA optimizados para Mamba (solo Linux/GPU)

```bash
pip install -e ".[mamba]"   # causal-conv1d + mamba-ssm
pip install -e ".[all]"     # lora + mamba
```

> **Nota macOS**: Los kernels CUDA (`mamba-ssm`, `causal-conv1d`) no están disponibles en macOS. Mamba funciona igualmente usando la implementación Python pura de HuggingFace (más lenta pero correcta).

---

## Uso desde otro proyecto

Una vez instalado en el entorno, el uso es idéntico a `be_great` original:

```python
from be_great import GReaT

# Con Mamba
model = GReaT(llm="state-spaces/mamba-370m-hf", epochs=50, batch_size=32)
model.fit(df)
synthetic = model.sample(n_samples=200)

# Con Transformer (sin cambios en la API)
model = GReaT(llm="distilgpt2", epochs=50, batch_size=32)
model.fit(df)
synthetic = model.sample(n_samples=200)
```

### Con LoRA

```python
model = GReaT(
    llm="state-spaces/mamba-370m-hf",
    epochs=50,
    batch_size=32,
    efficient_finetuning="lora",
)
model.fit(df)
synthetic = model.sample(n_samples=200)
```

### Save / Load

```python
model.save("./mi_modelo_mamba")
loaded = GReaT.load_from_dir("./mi_modelo_mamba")
synthetic = loaded.sample(n_samples=100)
```

---

## Modelos Mamba disponibles en HuggingFace

| ID | Parámetros | Recomendación |
|---|---|---|
| `state-spaces/mamba-130m-hf` | 130M | Prototipado rápido |
| `state-spaces/mamba-370m-hf` | 370M | Comparación con GPT-2 355M |
| `state-spaces/mamba-790m-hf` | 790M | Datasets grandes |
| `state-spaces/mamba-1.4b-hf` | 1.4B | Máxima calidad |

---

## Rendimiento en macOS (Apple Silicon)

Sin kernels CUDA, Mamba usa la implementación Python secuencial. Tiempos aproximados en M1 Max con dataset Iris (150 filas):

| Configuración | Tiempo aproximado |
|---|---|
| Mamba 130M, 5 epochs, bs=8 | ~3 min |
| Mamba 130M + LoRA, 10 epochs, bs=4 | ~24 min |
| distilgpt2, 3 epochs, bs=8 | ~1 min |

Para entrenamiento serio con Mamba en macOS, reducir epochs o usar un dataset más pequeño para prototipado.

---

## Validación

Los siguientes tests fueron ejecutados y pasaron correctamente:

```
✅ Test 1: Detección automática Mamba vs Transformer
✅ Test 2: Fit + Sample end-to-end con mamba-130m-hf
✅ Test 3: fp16 auto-deshabilitado para Mamba
✅ Test 4: LoRA + Mamba
✅ Test 5: Save/Load roundtrip preserva configuración Mamba
✅ Test 6: Retrocompatibilidad con modelos Transformer
```

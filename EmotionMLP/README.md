# Intent & Emotion MLP (65 labels)

Implementación en PyTorch del clasificador multilabel descrito en la especificación.

## 1. Estructura

```text
intent_mlp_project/
├── dataset/                 # Tus CSV; se buscan recursivamente
│   ├── source_a/
│   │   └── examples.csv
│   └── source_b/
│       └── nested/
│           └── examples.csv
├── artifacts/               # Se crea automáticamente
│   ├── cache/                # Embeddings y particiones reutilizables
│   └── runs/                 # Checkpoints, métricas y logs de cada run
├── labels.py                # Orden canónico de las 65 etiquetas
├── data.py                  # Lectura, validación y splits agrupados
├── embedder.py              # ModernBERT congelado
├── model.py                 # Arquitecturas A, B y C
├── metrics.py               # Métricas multilabel y umbrales
├── utils.py
├── trainer.py               # Entrenamiento
└── predict.py               # Inferencia individual o por CSV
```

## 2. Requisitos

Se recomienda Python 3.10 o posterior.

```bash
python -m venv .venv
source .venv/bin/activate       # macOS / Linux
# .venv\Scripts\activate      # Windows
python -m pip install --upgrade pip
```

Instala PyTorch según tu plataforma. Para CUDA, utiliza el comando recomendado por el selector oficial de PyTorch para tu versión de CUDA. Para CPU o Apple Silicon puedes instalar la distribución compatible con tu entorno.

Después:

```bash
pip install -r requirements.txt
```

El modelo `nomic-ai/modernbert-embed-base` se descarga desde Hugging Face en el primer uso, salvo que se indique `--local-files-only`.

## 3. Formato de los CSV

El entrenador busca todos los archivos `.csv` dentro de `dataset/`, incluyendo subdirectorios.

Cada CSV debe contener estas columnas, con los nombres exactos:

```text
current
conversation_history
[las 65 columnas de etiquetas listadas en labels.py]
rpg_comprehension
cyberpunk_comprehension
internet_comprehension
advanced_english_comprehension
history_available
```

El orden de las columnas no importa porque se accede a ellas por nombre. Los nombres de las 65 etiquetas son los definidos en `labels.py`; no se aceptan `tag_1`, `tag_2`, etc.

Reglas de validación:

- Las etiquetas deben ser `0` o `1`.
- Cada registro debe tener al menos una etiqueta positiva. Las 65 etiquetas en cero hacen que el registro sea inválido.
- Las cuatro puntuaciones de comprensión deben ser números finitos entre `0.0` y `1.0`.
- `history_available` debe ser `0` o `1`.
- Si `current` está vacío o solo contiene espacios, se transforma en `...`.
- Si `history_available=0`, el historial se ignora y su embedding es un vector de ceros.
- Si `history_available=1`, `conversation_history` debe contener texto; de lo contrario, la fila es inválida.
- Los archivos se leen como UTF-8 o UTF-8 con BOM. Se utiliza un lector CSV real, por lo que las comas, comillas y saltos de línea dentro de los campos están permitidos cuando el CSV está correctamente entrecomillado.

Columnas de metadatos opcionales para evitar leakage:

- `source_id`: identifica el dataset/fuente original. Si no se proporciona, se infiere de la carpeta inmediatamente dentro de `dataset/`; un CSV directamente dentro de `dataset/` se trata como una fuente independiente.
- `split_group_id`: identificador global de grupo; tiene prioridad máxima.
- `conversation_id`: agrupa todas las filas de una conversación dentro de una fuente.
- `augmentation_group_id`: agrupa una muestra con sus variantes generadas.
- `template_id`: agrupa registros generados por una misma plantilla.

Para cada fila se usa el primer identificador disponible en ese orden de prioridad: `split_group_id`, `conversation_id`, `augmentation_group_id`, `template_id`. Si ninguno existe, se agrupan duplicados exactos mediante un hash del mensaje actual y el historial. Los IDs locales se prefijan con `source_id` para evitar colisiones accidentales entre fuentes.

## 4. Embeddings

El encoder se carga congelado y se ejecuta en modo de inferencia. Ambos textos se prefijan así:

```text
classification: <texto>
```

Se usa mean pooling con la máscara de atención. No se agregan manualmente tokens `[CLS]` o `[SEP]` al texto.

- El mensaje actual se conserva hasta `--current-max-tokens` (por defecto 8192, limitado por la configuración del encoder).
- El historial se trunca conservando sus últimos 100 tokens de tokenizer.
- Los historiales ausentes producen un vector de ceros y `history_present=0`.
- Los embeddings originales se guardan en caché. La variante `l2` normaliza cada embedding de 768 dimensiones por separado durante la lectura de batches; no normaliza el vector concatenado completo.

La caché se guarda en `artifacts/cache/`. Incluye el fingerprint de los CSV, la configuración de ModernBERT y las particiones. Si los archivos no cambian, las siguientes ejecuciones reutilizan los embeddings. Usa `--rebuild-cache` para forzar una nueva extracción.

## 5. Entrenamiento

Comando recomendado para arquitectura B y comparación de embeddings originales/L2 con tres semillas:

```bash
python trainer.py
```

Equivale aproximadamente a:

```bash
python trainer.py \
  --architecture B \
  --embedding-mode both \
  --seeds 42,43,44 \
  --epochs 40 \
  --batch-size 512
```

Comparar las arquitecturas A, B y C además de ambas variantes de embeddings:

```bash
python trainer.py --architecture all --embedding-mode both --seeds 42,43,44
```

Ese comando ejecuta 18 runs (3 arquitecturas × 2 variantes × 3 semillas); requiere bastante tiempo de cómputo.

Para una prueba reducida de funcionamiento (no para medir calidad):

```bash
python trainer.py --architecture B --embedding-mode original --seeds 42 --epochs 2 --batch-size 32 --embedding-batch-size 4
```

Opciones útiles:

```bash
python trainer.py --help
```

- `--device auto|cpu|cuda|cuda:0|mps`
- `--skip-invalid-rows`: omite filas inválidas, pero las reporta; por defecto el entrenador se detiene ante datos inválidos.
- `--disable-source-test`: desactiva el test de fuentes no vistas.
- `--source-test-fraction 0.10`: fracción de fuentes reservadas para el test adicional.
- `--num-workers 0`: workers del DataLoader; empieza con 0 para máxima compatibilidad.
- `--deterministic`: solicita operaciones deterministas cuando PyTorch dispone de ellas.

### Particiones

Se crea una división 80/10/10 agrupada en train/validation/test después de reservar el conjunto de fuentes no vistas. Es decir, la proporción 80/10/10 aplica al conjunto restante, no al total bruto cuando existe un source-held-out test. La asignación es una heurística multilabel agrupada; las filas de un mismo grupo no se separan.

El test de fuentes no vistas se forma reservando fuentes completas. Se recomienda disponer de al menos cuatro `source_id` distintos. Si hay menos, el entrenador lo informa y omite esa evaluación adicional.

Los umbrales se ajustan por etiqueta utilizando validation y permanecen congelados para ambos tests. La selección de checkpoint utiliza Macro F1 de validation con umbral 0.5.

## 6. Artefactos

Cada run crea una carpeta como:

```text
artifacts/runs/arch_B_emb_l2_seed_42/
├── best_model.pt
├── thresholds.json
├── training_history.csv
├── validation_metrics_tuned.json
├── test_metrics.json
├── unseen_source_test_metrics.json   # si hay source-test
└── run_summary.json
```

El checkpoint incluye arquitectura, orden de etiquetas y dominios, configuración del encoder, método de pooling, normalización, umbrales y pesos del MLP.

## 7. Inferencia individual

Ejemplo:

```bash
python predict.py \
  --checkpoint artifacts/runs/arch_B_emb_original_seed_42/best_model.pt \
  --current "That's a sick build!" \
  --history "We were discussing the player's new equipment." \
  --history-available 1 \
  --rpg-comprehension 0.90 \
  --cyberpunk-comprehension 0.70 \
  --internet-comprehension 0.95 \
  --advanced-english-comprehension 0.90
```

Si no hay historial, omite `--history` y `--history-available`, o indica `--history-available 0`. Si `current` llega vacío, se procesa como `...`.

Para producir JSON:

```bash
python predict.py --checkpoint PATH/to/best_model.pt --current "Hello" --json-output
```


## 8. Inferencia por CSV

El CSV de inferencia necesita `current` y las cuatro columnas de comprensión. Puede incluir `conversation_history` y `history_available`.

```bash
python predict.py \
  --checkpoint artifacts/runs/arch_B_emb_original_seed_42/best_model.pt \
  --input-csv messages_to_classify.csv \
  --output-csv messages_predictions.csv
```

El resultado incluye `predicted_labels`, una columna de probabilidad y otra booleana `pred_...` por cada etiqueta.

## 9. Notas de diseño

- La loss es `BCEWithLogitsLoss`; el modelo devuelve logits sin Sigmoid durante entrenamiento.
- El optimizer es AdamW, con weight decay excluido de biases y parámetros de LayerNorm.
- Scheduler: warmup y cosine decay; clipping de gradiente a 1.0.
- Early stopping usa Macro F1 de validation.
- `emotional_neutral` no recibe una restricción dura en inferencia. El programa reporta cuando coexiste con otra emoción, preservando las predicciones sigmoid independientes para que se puedan inspeccionar.
- Si hay una etiqueta con cero positivos en todo el dataset, se avisa. Ningún clasificador puede aprender de forma fiable esa etiqueta sin positivos.
- La división agrupada es una heurística aproximada, no una implementación formal de iterative stratification. Revisa `data_report.json` y los supports por etiqueta en los informes.

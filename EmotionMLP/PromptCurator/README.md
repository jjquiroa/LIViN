# PromptCurator (.NET 10)

Worker CLI multiplataforma para traducir y curar un JSONL grande utilizando dos endpoints vLLM compatibles con OpenAI. Hugging Face es el almacenamiento persistente y la fuente de verdad de los checkpoints. El equipo que ejecuta el worker solo conserva artefactos temporales durante el comando actual.

## Qué cambió

- Ya no existe el comando independiente `download`.
- Ya no existe el comando independiente `upload`.
- `translate` lee el JSONL original directamente desde Hugging Face mediante streaming HTTP. No guarda una copia completa local.
- `curate` lee los shards traducidos directamente desde Hugging Face. Tampoco guarda una copia local persistente del intermedio.
- Cada checkpoint es un fragmento JSONL y su manifiesto publicados en **un único commit** de Hugging Face.
- SQLite, rutas de Kaggle, secretos de Kaggle y estado local persistente fueron eliminados.
- El token se obtiene de `HF_TOKEN`; `--token` es el fallback.
- Los fragmentos locales de salida, archivos temporales y cachés auxiliares viven en un workspace aleatorio del directorio temporal del sistema. Se eliminan al terminar. Si el proceso termina abruptamente, una ejecución posterior elimina los workspaces abandonados cuando puede adquirir su lease exclusivo.
- `--hardware` configura concurrencia; la validación también comprueba que el runtime Python actual exponga CUDA o XLA cuando el perfil lo exige, y que el endpoint vLLM anuncie el modelo esperado.

## Arquitectura

```text
PromptCurator/
├── Program.cs
├── appsettings.json
├── PromptCurator.csproj
├── requirements.txt
├── Prompts/
│   ├── translation_prompt_data.txt
│   └── curation_prompt_data.txt
├── Configuration/
├── Domain/
├── Application/
│   ├── PipelineService.cs
│   ├── RunIdentity.cs
│   └── CheckpointCoordinator.cs
└── Infrastructure/
    ├── Hardware/
    ├── HuggingFace/
    │   ├── HuggingFaceHubClient.cs
    │   ├── RemoteCheckpointStore.cs
    │   ├── HuggingFaceTokenProvider.cs
    │   └── hf_worker.py
    ├── IO/
    │   ├── JsonlStreamReader.cs
    │   ├── TemporaryWorkspace.cs
    │   └── PromptLoader.cs
    └── LLM/
```

### Repositorio remoto

Con la configuración predeterminada, los archivos persistentes quedan organizados así:

```text
EmotionMLPCorpus/
├── data/
│   └── prompt_raw.jsonl
├── data_translated/
│   └── <translation-run-id>/
│       ├── part-000001.jsonl
│       ├── part-000002.jsonl
│       └── ...
├── data_cleaned/
│   └── <curation-run-id>/
│       ├── part-000001.jsonl
│       ├── part-000002.jsonl
│       └── ...
└── .promptcurator/v1/
    ├── translate/<translation-run-id>/manifest.json
    └── curate/<curation-run-id>/manifest.json
```

Las rutas y los nombres de carpetas se pueden cambiar desde `Dataset` en `appsettings.json`. Los IDs son fingerprints SHA-256, no dependen de Kaggle, Colab, Lightning, concurrencia, perfil de hardware ni presupuesto de tiempo.

### Identidad de las ejecuciones

La ejecución de traducción se identifica usando el repositorio, la ruta, el blob inmutable del JSONL, el modelo, `ModelRevision` opcional, el hash del prompt, temperatura, máximo de tokens, formato de respuesta y límite de registros.

La ejecución de curación se identifica usando el ID de la traducción de entrada, modelo, `ModelRevision` opcional, hash del prompt de curación ya parametrizado, opciones de generación, cantidad máxima de reparaciones y límite. Cuando el servidor sirve pesos diferentes bajo el mismo alias de modelo, configura `ModelRevision` con un identificador inmutable para no reutilizar resultados de otra versión.

Por tanto:

- Cambiar de GPU a TPU no crea otra ejecución.
- Cambiar la concurrencia no crea otra ejecución.
- Cambiar el límite de runtime no crea otra ejecución.
- Cambiar el JSONL de origen, modelo o prompt sí crea otra ejecución.
- `--limit 500` y la ejecución completa tienen checkpoints separados.

### Garantías del checkpoint

1. Cada shard tiene un nombre determinista, un rango de líneas de origen, cantidad de registros, tamaño y SHA-256.
2. Los resultados se publican en orden de `sourceLine`.
3. Un shard y el manifiesto que avanza el cursor se incluyen en el mismo commit del Hub.
4. El commit utiliza `parent_commit`. Si el branch remoto cambió desde que se leyó, el commit no debe sobrescribir la actualización concurrente.
5. Antes de reintentar una publicación cuyo resultado de red sea incierto, el worker vuelve a leer el manifiesto remoto.
6. El manifiesto valida que sus cursores, cantidad de registros y ledger de shards coincidan.
7. La traducción conserva `NextSourceByteOffset`; al reanudar, solicita HTTP Range desde ese byte exacto del archivo original, fijado a una revisión de Git inmutable.
8. La curación vuelve a leer los shards de traducción necesarios y omite `sourceLine` ya confirmados.

La garantía es *at-least-once* para inferencias que todavía no se han confirmado y *exactly-once* para los resultados visibles en el ledger remoto: una llamada al modelo puede repetirse si el proceso cae antes del commit, pero el resultado persistido no se duplica ni se salta el cursor.

No ejecutes dos workers diferentes simultáneamente sobre el mismo stage y run ID esperando que compartan el procesamiento. `parent_commit` y las comprobaciones del manifiesto protegen el estado remoto; ante una carrera, uno de los workers se detiene y debe volver a iniciarse desde el último cursor remoto.

## Requisitos

1. .NET SDK 10.
2. Python 3.10 o posterior.
3. Dependencias Python:

   ```bash
   python -m pip install -r requirements.txt
   ```

4. Un token de Hugging Face con permiso de lectura y escritura sobre el repositorio de dataset.
5. Los dos servidores vLLM ya iniciados y accesibles desde el worker, con endpoints `GET /v1/models` y `POST /v1/chat/completions`.
6. Un runtime acelerado para los perfiles `gpu` y `tpu`: PyTorch con CUDA para GPU, o PyTorch/XLA para TPU.

La aplicación **no inicia vLLM ni instala los modelos**. Los endpoints y modelos configurados deben estar disponibles antes de ejecutar las fases.

### Hardware y endpoints remotos

El validador `gpu`/`tpu` comprueba el dispositivo visible para el Python que ejecuta `hf_worker.py`. El validador vLLM comprueba por separado que el endpoint anuncia el modelo configurado.

Si el servidor vLLM está en otra máquina, el dispositivo del worker no demuestra qué acelerador usa el servidor remoto. En ese caso, configura `RequiresAccelerator` según tu entorno de ejecución y utiliza un endpoint de inferencia cuya infraestructura ya hayas validado. Los endpoints OpenAI-compatible estándar no exponen un campo universal y fiable para certificar el modelo físico de GPU/TPU remoto.

## Configuración

Edita `appsettings.json`.

### Dataset y Hugging Face

```json
{
  "Dataset": {
    "RepoId": "superwarrior-2467/EmotionMLPCorpus",
    "FilePathInRepo": "data/prompt_raw.jsonl",
    "Revision": "main",
    "TranslationOutputRoot": "data_translated",
    "CurationOutputRoot": "data_cleaned",
    "CheckpointRoot": ".promptcurator/v1",
    "TemporaryDirectory": ""
  },
  "HuggingFace": {
    "RepoId": "superwarrior-2467/EmotionMLPCorpus",
    "Revision": "main",
    "RepoType": "dataset",
    "PythonExecutable": "python",
    "WorkerScript": "Infrastructure/HuggingFace/hf_worker.py",
    "CommitRetries": 5
  }
}
```

`Dataset:Revision` es la revisión de la fuente de entrada; puede ser una rama o SHA. El archivo se resuelve a un blob ID y a una revisión exacta antes de comenzar. `HuggingFace:Revision` es el branch de escritura, normalmente `main`, y debe ser modificable por el token.

`Dataset:RepoId` y `HuggingFace:RepoId` deben ser iguales. El programa valida esta condición.

### Endpoints vLLM

Los valores predeterminados son ejemplos:

- Traducción: `http://127.0.0.1:8000/v1`, modelo `OBLITERATUS/qwen3.8-8b-abliterated`.
- Curación: `http://127.0.0.1:8001/v1`, modelo `OBLITERATUS/qwen4-35b-a3b-abliterated`.

Actualiza `BaseUrl`, `Model`, `ApiKey`, `Temperature`, `MaxTokens` y `UseJsonResponseFormat`. El perfil seleccionado determina las concurrencias y timeouts por solicitud.

### Parámetros de checkpoint

| Opción | Predeterminado | Función |
|---|---:|---|
| `CheckpointEveryRecords` | 2.500 | Cantidad objetivo por ventana de procesamiento. |
| `CheckpointIntervalMinutes` | 10 | Permite publicar una ventana parcial cuando el lector tarda en reunir suficientes registros. |
| `MaxShardBytes` | 256 MiB | Tamaño máximo de un fragmento JSONL remoto. |
| `MaxOutputRepairAttempts` | 2 | Reparaciones permitidas de JSON inválido en curación. |
| `MaxRuntimeMinutes` | 0 | Presupuesto por comando; 0 significa sin límite configurado. |

Cada ventana de procesamiento se publica en uno o varios shards acotados por registros y bytes. Un presupuesto de tiempo es *soft*: termina la ventana actual, publica lo que se haya completado y se detiene en un checkpoint. Una interrupción abrupta puede hacer que se repitan inferencias de la ventana no publicada, pero nunca se adelanta el manifiesto.

## Autenticación

Primero se consulta `HF_TOKEN`. Si no existe, se utiliza `--token`.

Linux/macOS:

```bash
export HF_TOKEN="hf_..."
```

En notebooks o studios, guarda `HF_TOKEN` en el mecanismo de secretos de la plataforma y expórtalo como variable de entorno antes de ejecutar .NET.

También existe el fallback solicitado en CLI:

```bash
dotnet run -c Release -- translate --token "hf_..." --hardware gpu
```

La variable de entorno es preferible: pasar el token directamente en la línea de comandos puede dejarlo visible en el historial del shell o en la lista de argumentos del proceso. El worker Python lo recibe por `HF_TOKEN`, nunca como argumento.

El token no se serializa, no se almacena en los manifests y no se imprime en logs.

## Preparar un runtime nuevo

La aplicación no necesita que la ejecución anterior conserve archivos. Cada nueva sesión solo debe instalar el runtime y configurar el token:

```bash
python -m pip install -r requirements.txt

# Solo si el entorno no incluye .NET 10:
curl -fsSL https://dot.net/v1/dotnet-install.sh -o /tmp/dotnet-install.sh
bash /tmp/dotnet-install.sh --channel 10.0 --install-dir "$HOME/.dotnet"
export PATH="$HOME/.dotnet:$PATH"

dotnet --info
```

En Google Colab, una forma de cargar el secreto guardado en Colab Secrets es:

```python
from google.colab import userdata
import os
os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
```

En Lightning Studios, configura `HF_TOKEN` como variable/secreto del entorno antes de iniciar el proceso. En otras plataformas, basta con exportar la misma variable. Los perfiles `gpu`/`tpu` requieren que el runtime incluya PyTorch con CUDA o PyTorch/XLA, respectivamente; no se instala ni se selecciona el acelerador desde la aplicación.

## Ejecución

Desde el directorio del proyecto, instala los requisitos Python y compila .NET:

```bash
python -m pip install -r requirements.txt
dotnet restore
dotnet build -c Release
```

Traducir:

```bash
dotnet run -c Release -- translate --hardware gpu
```

Curar:

```bash
dotnet run -c Release -- curate --hardware gpu
```

Pipeline completo:

```bash
dotnet run -c Release -- run-all --hardware gpu
```

Prueba de 500 registros:

```bash
dotnet run -c Release -- run-all --hardware gpu --test
```

Límite explícito:

```bash
dotnet run -c Release -- translate --hardware gpu --limit 1000
```

Presupuesto de 55 minutos:

```bash
dotnet run -c Release -- run-all --hardware gpu --max-runtime-minutes 55
```

Puedes cambiar `--hardware gpu` por `--hardware tpu` cuando el runtime y los endpoints estén preparados para TPU.

## Reanudación: ejemplo

Supón que `translate` publicó correctamente 20.000 registros y la plataforma terminó el proceso. El manifiesto remoto conserva:

```json
{
  "checkpoint": {
    "committedThroughSourceLine": 20000,
    "committedRecords": 20000,
    "nextSourceByteOffset": 16834021,
    "nextShardNumber": 9
  }
}
```

En otra ejecución/instancia:

```bash
dotnet run -c Release -- translate --hardware tpu
```

El programa vuelve a resolver la fuente, localiza el mismo run ID porque el blob y la configuración no cambiaron, lee el manifiesto, abre la URL del archivo original con HTTP Range desde `nextSourceByteOffset` y continúa desde la siguiente línea. Los primeros 20.000 registros no se vuelven a traducir.

Para `curate`, el programa consulta el manifiesto de traducción, abre los shards traducidos que necesita y salta cualquier `sourceLine` ya confirmado en el manifiesto de curación.

No necesitas montar una carpeta de resultados de una ejecución anterior, conservar SQLite ni usar un disco persistente de la plataforma.

## Límites y operación segura

- Los checkpoints persistentes viven en Hugging Face. La disponibilidad de red y los permisos de escritura del token son necesarios para confirmar cada ventana.
- Se requiere que el branch de salida permanezca disponible y no se reescriba/rebase de forma externa.
- Si alguien modifica el JSONL original, su blob ID cambia y se crea otra ejecución.
- Si cambia el prompt, el modelo o sus parámetros, se crea otra ejecución para no mezclar resultados incompatibles.
- Si `translate` está incompleto, `curate` procesa únicamente los shards que ya están publicados. Vuelve a ejecutar `curate` después de que `translate` publique más.
- No borres manualmente `.promptcurator/v1` ni los shards remotos si deseas conservar la capacidad de reanudación.
- Los nombres `gpu` y `tpu` son perfiles de concurrencia; la detección local y la comprobación de `/v1/models` se ejecutan aparte.

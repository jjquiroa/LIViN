# PromptCurator (.NET 10)

Worker/CLI para descargar, traducir y curar JSONL grande con dos servidores vLLM OpenAI-compatible. Está pensado para ejecución por fases y reanudación después de interrupciones.

## 1. Arquitectura

```text
PromptCurator/
├── Program.cs                         # CLI System.CommandLine + Generic Host
├── PromptCurator.csproj
├── appsettings.json                  # dataset, prompts, endpoints y perfiles
├── Prompts/
│   ├── translation_prompt_data.txt   # prompt original suministrado
│   └── curation_prompt_data.txt      # prompt original suministrado
├── Configuration/                    # Options + perfiles de hardware
├── Domain/                           # RawPrompt, TranslatedPrompt, CuratedPrompt
├── Application/
│   ├── PipelineService.cs            # orquestación de fases
│   ├── PromptTranslationService.cs
│   ├── PromptCurationService.cs      # valida bridge/reconstructed
│   └── UploadCoordinator.cs          # commits periódicos y shards ordenados
└── Infrastructure/
    ├── Checkpoints/CheckpointStore.cs # SQLite WAL + escritor por lotes
    ├── HuggingFace/                  # streaming download, secretos y hf upload
    ├── IO/                           # JSONL streaming, paths y prompt loader
    └── LLM/VllmChatClient.cs         # /v1/chat/completions + retries
```

### Checkpoint y consistencia

- SQLite (`stage_results`) es la fuente de verdad. La clave de cada fila es `(run_id, stage, source_line)`; se usa la línea física del JSONL, no `id`, porque el dataset puede tener IDs duplicados o vacíos.
- El resultado JSON y su marca de finalización se escriben en la misma transacción SQLite. Una fila no se considera completa antes del `COMMIT`.
- Un canal acotado y un único escritor SQLite agrupan múltiples resultados en una transacción, evitando que todas las llamadas concurrentes compitan por el lock de escritura. SQLite usa WAL + `synchronous=FULL` para priorizar la durabilidad de los commits.
- Los JSONL `translated` y `curated` son exportaciones derivadas. Al terminar cada fase se reconstruyen desde SQLite en un archivo temporal y se reemplazan atómicamente. Por eso no existe la ventana típica de `append + checkpoint` que duplica filas si el proceso muere después del append y antes del marcador.
- Las fases `translate` y `curate` cargan los índices completados y saltan las filas persistidas.

### Subida periódica

`curate` llama al coordinador de publicación conforme se guardan resultados. Cuando se alcanza `UploadEveryRecords` o vence `UploadIntervalMinutes`, se publica el prefijo curado contiguo. Los shards se escriben como `data_cleaned/part-00001.jsonl`, `part-00002.jsonl`, etc. Los ensayos limitados se aíslan en `data_cleaned/test-limit-500/`.

Cada shard tiene un tamaño objetivo `UploadShardRecords` (25.000 por defecto). Se usa un commit por shard para limitar el coste de repetir una subida, evitar re-subir el archivo monolítico de varios GB y mantener los commits en una frecuencia moderada. El `hf upload` oficial utiliza el mecanismo de subida del Hub (incluidos archivos grandes LFS/Xet) y crea el commit. La aplicación marca el shard como publicado en SQLite solamente después de que el proceso `hf` termina con código 0. Si Kaggle cae entre el commit remoto y el marcador SQLite, el mismo shard determinista se vuelve a subir al reanudar; el destino es el mismo y su contenido es idéntico.

La publicación conserva el orden original: si una inferencia temprana está retrasada, los resultados posteriores esperan a que el hueco se complete antes de formar el siguiente shard.

## 2. Requisitos externos

1. .NET SDK 10.
2. Dos servidores vLLM accesibles desde el worker, compatibles con `POST /v1/chat/completions`.
3. CLI oficial de Hugging Face (`hf`), que se instala con:

   ```bash
   python -m pip install --upgrade huggingface_hub
   hf --version
   ```

4. Un token de Hugging Face con permiso de lectura al dataset privado y permiso de escritura al repositorio de destino.

La aplicación no inicia vLLM ni instala modelos en el dispositivo de Kaggle. Los endpoints de `appsettings.json` deben apuntar a los servidores que ya estén ejecutándose.

## 3. Configuración

Edita `appsettings.json`:

- `Dataset`: ruta remota, rutas locales y base de datos SQLite.
- `HuggingFace`: repositorio destino, tipo, revisión, nombre del secreto de Kaggle y ejecutable `hf`.
- `Vllm:Translation`: modelo y endpoint del traductor.
- `Vllm:Curation`: modelo y endpoint del curador.
- `Hardware:Profiles`: concurrencia, batch del escritor SQLite, timeouts, reintentos y endpoints por perfil.
- `Pipeline`: umbral de publicación, intervalo temporal y tamaño de shard.

Los modelos predeterminados corresponden a los indicados en los archivos suministrados:

- Traducción: `OBLITERATUS/qwen3.8-8b-abliterated`.
- Curación: `OBLITERATUS/qwen4-35b-a3b-abliterated`.

Los valores `8000` y `8001` son ejemplos locales. En Kaggle normalmente habrá que reemplazarlos por las URL/IP accesibles del servidor vLLM. Si ambos modelos se sirven desde el mismo servidor, se puede poner el mismo `BaseUrl` en ambas fases y configurar `--served-model-name` para que coincida con el `Model` de cada fase.

### Perfiles

- `cpu`: concurrencia pequeña y `AllowCuration=false`; permite descargar y traducir, pero bloquea `curate` y `run-all` antes de empezar. Cambia esto únicamente si deliberadamente deseas ejecutar el modelo de curación en una infraestructura CPU compatible.
- `gpu`: concurrencia moderada para un servidor GPU.
- `tpu`: concurrencia mayor como punto de partida para un vLLM instalado con backend TPU.

Los números no representan la memoria disponible ni garantizan que un modelo de 35B quepa en una T4/P100. Son límites del worker .NET. El tamaño real del modelo, la cuantización, el KV cache y la capacidad del servidor deben validarse en el host de inferencia. El backend TPU también debe existir en el servidor; seleccionar `--hardware tpu` solo ajusta concurrencia, timeout y endpoints del cliente.

`BatchSize` de cada perfil es el máximo de resultados agrupados en una transacción SQLite. No es un batch enviado por HTTP: las solicitudes de chat se envían concurrentemente y vLLM se ocupa del continuous batching del lado del servidor.

## 4. Secretos de Hugging Face

### Kaggle

1. En Kaggle, crea un secreto llamado `HF_TOKEN` (o el nombre que pongas en `HuggingFace:KaggleSecretName`).
2. Adjunta el secreto al notebook.
3. Mantén `UseKaggleSecrets=true`.

El proveedor invoca brevemente `python` y lee el valor mediante `kaggle_secrets.UserSecretsClient`. El token no se imprime ni se guarda en `appsettings.json`. Para `hf upload`, se transmite a la variable `HF_TOKEN` del proceso hijo solamente; no se incluye en argumentos ni en los logs del worker.

### Desarrollo local

```bash
dotnet user-secrets set "HuggingFace:Token" "hf_..."
```

Asegúrate de ejecutar con `DOTNET_ENVIRONMENT=Development` para que Generic Host cargue User Secrets. También se puede suministrar el valor desde un proveedor de configuración seguro usando la clave `HuggingFace:Token`.

## 5. Ejecución

Desde el directorio del proyecto:

```bash
dotnet restore
dotnet build -c Release
```

Comandos por fase:

```bash
# Descarga streaming con reanudación HTTP Range/ETag
dotnet run -c Release -- download --hardware gpu

# Traducción; salta source_line ya guardados en SQLite
dotnet run -c Release -- translate --hardware gpu

# Curación + commits periódicos a data_cleaned/part-xxxxx.jsonl
dotnet run -c Release -- curate --hardware gpu

# Publica cualquier shard contiguo pendiente
dotnet run -c Release -- upload --hardware gpu

# Pipeline completo
dotnet run -c Release -- run-all --hardware gpu
```

### Test de 500 registros

`--test` equivale a `--limit 500`. Descarga únicamente los primeros 500 registros no vacíos del JSONL remoto, y ejecuta ambas fases y la subida sobre ese subconjunto. El test usa sus propios archivos, clave de ejecución SQLite y carpeta remota:

```bash
dotnet run -c Release -- run-all --hardware gpu --test
```

También se pueden ejecutar las fases por separado:

```bash
dotnet run -c Release -- download  --hardware gpu --limit 500
dotnet run -c Release -- translate --hardware gpu --limit 500
dotnet run -c Release -- curate    --hardware gpu --limit 500
dotnet run -c Release -- upload    --hardware gpu --limit 500
```

Para probar un límite distinto:

```bash
dotnet run -c Release -- run-all --hardware gpu --limit 1000
```

Los límites tienen namespaces diferentes (`limit-500`, `limit-1000` y `full`); una prueba no ensucia los checkpoints de la ejecución completa.

### Kaggle: instalación de .NET 10 si el runtime no lo incluye

```bash
curl -fsSL https://dot.net/v1/dotnet-install.sh -o /tmp/dotnet-install.sh
bash /tmp/dotnet-install.sh --channel 10.0 --install-dir "$HOME/.dotnet"
export PATH="$HOME/.dotnet:$PATH"
dotnet --info
```

Luego instala `huggingface_hub`, restaura y ejecuta `run-all` como arriba. Comprueba antes que el runtime puede alcanzar los endpoints vLLM configurados.

## 6. Reinicio y operación en Kaggle

- Si el proceso se interrumpe pero los archivos de `/kaggle/working/promptcurator` siguen presentes, vuelve a ejecutar exactamente el mismo comando y el mismo `--hardware`/`--limit`. `download` retoma un `.partial` mediante Range/ETag; `translate` y `curate` saltan filas cuyo resultado ya está confirmado en SQLite; `curate` también consulta el ledger de shards subidos.
- No borres `checkpoints.sqlite3`, `checkpoints.sqlite3-wal` ni `checkpoints.sqlite3-shm` mientras se procesa.
- El directorio contiene las exportaciones JSONL, la base SQLite y los shards locales creados antes de subirlos. Reserva espacio para el dataset crudo, el intermedio, el curado y el DB/WAL; el pico de disco puede exceder ampliamente el tamaño de 3 GB del original.
- **Límite de persistencia de Kaggle:** SQLite protege frente a caída del proceso y reinicios que conserven `/kaggle/working`. Si Kaggle destruye completamente la VM y elimina su disco efímero, ningún checkpoint exclusivamente local puede sobrevivir. Guarda/monta una copia persistente del directorio de trabajo entre sesiones. Los shards curados ya confirmados en Hugging Face sí permanecen en el repositorio.

## 7. Salidas y esquema

- `raw_prompts[.limit-N].jsonl`: `RawPrompt` sin modificar.
- `translated_prompts[.limit-N].jsonl`: metadata original + `prompt` original + `translatedPrompt` en inglés + `sourceLine` estable para reanudar la fase siguiente.
- `curated_prompts[.limit-N].jsonl`: metadata original + `prompt` + `translatedPrompt` + exactamente una decisión no nula entre `bridge` y `reconstructed`.
- `checkpoints.sqlite3`: resultados por fase y ledger de commits/shards.
- `shards/part-xxxxx.jsonl`: fragmentos locales idénticos a los publicados.

El modelo de curación se valida antes de guardar: el JSON de respuesta debe tener exactamente las dos claves `bridge` y `reconstructed`, un único string no vacío y el otro valor `null`. Si no cumple, se vuelve a solicitar una reparación hasta `MaxOutputRepairAttempts`; si sigue inválido, la fase se detiene sin marcar ese registro como completo.

## 8. Notas de diseño

- No se paraleliza la escritura del mismo JSONL. Las inferencias son concurrentes, pero la persistencia se serializa por un canal acotado.
- No se realiza `append` directo al JSONL final concurrentemente. SQLite almacena payload y checkpoint atómicos; el export reemplaza el archivo completo.
- El token no se escribe a disco ni se incluye en los argumentos del proceso `hf`.
- Los reintentos de vLLM aplican a errores de red, timeout, HTTP 408/429 y 5xx, respetan `Retry-After` y nunca reintentan una cancelación solicitada por el usuario.

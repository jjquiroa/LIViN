# Procedural Prompt Engine (.NET 10)

Generador determinista de prompts conversacionales. No usa modelos de IA, servicios externos ni APIs en tiempo de ejecución. Los datos narrativos se leen desde `data/catalog.json`.

## Contenido incluido

- 5 mundos: fantasía medieval, cyberpunk, contemporáneo, cultura digital e historia/realeza del siglo XVIII.
- 15 personajes, 10 lugares y 10 motivos por mundo.
- 20 dinámicas generales; 8 pueden justificar crossovers y tienen una redacción alternativa para el modo local.
- Motor de indexación combinatoria sin materializar el producto cartesiano.
- Validación de subgéneros, IDs, etiquetas requeridas/excluidas y etiquetas de puente.
- Serialización JSONL mediante `System.Text.Json` Source Generation.
- Herramienta Python offline para auditar, combinar lotes editoriales y seguir el progreso del catálogo.

## Requisitos

- .NET SDK 10.0 o posterior.
- Python 3.10 o posterior, solo para la herramienta de catálogo.

No se necesitan paquetes NuGet externos.

## Ejecutar

Desde la raíz de la solución:

```bash
dotnet build ProceduralPromptEngine.sln -c Release

dotnet run --project src/ProceduralPromptEngine -- \
  data/catalog.json \
  output/prompts.jsonl \
  20261128 \
  1500000 \
  0
```

El quinto argumento opcional es `startIndex`. Para producir un fragmento posterior de la misma secuencia, puede usarse el mismo `seed` con otro `startIndex`; por ejemplo, `startIndex=1500000` para el siguiente bloque. Cada bloque debe tener un tamaño divisible por cinco. El motor reconstruye los cursores reproduciendo las selecciones anteriores, por lo que los bloques no se solapan, aunque reanudar muy lejos del inicio requiere volver a recorrer el prefijo.

Argumentos en orden: `catalog.json`, `output.jsonl`, `seed`, `count`, `startIndex`.

Para ver la ayuda:

```bash
dotnet run --project src/ProceduralPromptEngine -- --help
```

Para ejecutar una comprobación integrada de reproducibilidad, unicidad, continuidad de rangos y proporción crossover:

```bash
dotnet run --project src/ProceduralPromptEngine -- --self-test data/catalog.json
```

El generador escribe JSON Lines (un objeto JSON por línea) en UTF-8 sin BOM. Escribe primero a un archivo temporal y sustituye el destino solo cuando la generación termina correctamente.

## Garantía matemática de unicidad

El motor no selecciona elementos con `Random` ni almacena millones de combinaciones.

### 1. Espacio de combinaciones

Para una generación de un mundo, el índice se descompone en estas bases:

`(personajeA, personajeB, lugar, motivo, dinámica)`

El segundo personaje se obtiene de un conjunto de `n - 1` valores y se transforma para excluir el índice de A. Por tanto, A y B siempre son distintos.

Para un crossover, las bases son:

`(mundoA, mundoB, personajeA, personajeB, lugarA, motivoA, dinámica)`

Se enumeran pares de mundos ordenados con `mundoA != mundoB`. El personaje A, el lugar y el motivo pertenecen al mundo principal; el personaje B pertenece al segundo mundo. La dinámica debe tener `supportsCrossover=true` y requerir al menos una etiqueta `bridge:*` que la ubicación seleccionada proporcione.

### 2. Permutación del índice

Cada espacio bruto se recorre con:

`P(i) = (a * i + b) mod N`

`a` se elige de forma que `gcd(a, N) = 1`. Esta condición convierte la transformación en una permutación de todos los índices. `UInt128` evita que el producto intermedio desborde antes del módulo.

Las combinaciones incompatibles se descartan. Como cada índice bruto aparece una sola vez, una combinación válida tampoco puede volver a aparecer. El motor conserva solo los catálogos, los cursores y el prompt que está escribiendo: no crea una lista de millones de tuplas.

La garantía es por secuencia/semilla. Dos semillas distintas pueden ordenar el mismo espacio de forma diferente y, por tanto, pueden compartir combinaciones. `GenerateRange(seed, startIndex, count)` permite obtener fragmentos contiguos sin solapamientos; para reconstruir el estado en un índice avanzado vuelve a recorrer las selecciones válidas anteriores, así que es determinista, pero el coste de reanudación crece con `startIndex`.

### 3. Semilla y reproducibilidad

La semilla se mezcla con una función SplitMix64 fija y luego controla:

- el desplazamiento y multiplicador de la permutación del espacio normal;
- el desplazamiento y multiplicador de la permutación crossover;
- la fase de las posiciones crossover.

No se usa `System.Random`, cuya secuencia no debe tratarse como contrato de persistencia entre implementaciones del runtime. El mismo catálogo, versión del código, semilla y cantidad producen la misma secuencia.

### 4. Exactamente 20%

El total solicitado debe ser múltiplo de cinco. Cada bloque de cinco posiciones contiene exactamente una posición crossover; la semilla desplaza la fase:

`(indice + fase) % 5 == 0`

Para 1,500,000 prompts: 1,200,000 normales y 300,000 crossovers.

## Capacidades del catálogo de muestra

Con 15 personajes, 10 lugares, 10 motivos y 20 dinámicas por mundo (8 dinámicas puente y 12 dinámicas locales), los espacios brutos son:

- Normal: `5 × 15 × 14 × 10 × 10 × 20 = 2,100,000` índices.
- Crossover: `5 × 4 × 15 × 15 × 10 × 10 × 8 = 3,600,000` índices.

El catálogo de muestra tiene 1,256,640 combinaciones normales válidas usando únicamente las 12 dinámicas locales (sin depender de las dinámicas puente). Si también se permiten las ocho dinámicas puente en modo local, el total asciende a 1,466,080. El espacio crossover contiene 897,680 combinaciones válidas. Así, el catálogo inicial ya tiene capacidad suficiente para la tanda de 1.5 millones (1,200,000 normales y 300,000 crossovers), incluso sin depender de las combinaciones normales adicionales que permiten las ocho dinámicas puente.

Estos números se refieren al catálogo incluido. Al modificar las etiquetas, el conjunto válido puede cambiar. El motor detecta el agotamiento y falla explícitamente; no duplica silenciosamente combinaciones.

## Semántica de coherencia

Cada personaje, lugar, motivo y dinámica tiene:

- `subgenre`: debe estar declarado por el mundo que contiene al registro. Las dinámicas pueden usar `transversal` o un subgénero concreto; en crossover, un subgénero concreto debe existir en ambos mundos.
- `tags`: capacidades/rasgos que el elemento aporta al contexto.
- `requiredTags`: deben estar aportadas por el mundo o por otro elemento seleccionado. Un elemento no puede satisfacer su propio requisito.
- `excludedTags`: no deben estar aportadas por el mundo ni por otro elemento seleccionado.

El contexto añade `world:<world-id>` y las etiquetas generales del mundo. Cada elemento aporta además `subgenre:<subgenre>` a los demás elementos. Cada mundo define `languageGuide`, una instrucción de voz/registro que el renderer inserta en el prompt sin codificar reglas de estilo por ID dentro del motor.

Para los crossovers, `supportsCrossover` requiere `crossoverPromptText` y al menos una etiqueta requerida `bridge:*`. El validador comprueba que cada mundo tenga al menos una ubicación que proporcione todos los puentes exigidos por cada dinámica crossover.

Ejemplos:

```json
{
  "id": "dyn-bridge-portal",
  "name": "Anomalía de portal",
  "subgenre": "transversal",
  "promptText": "Un umbral local se abre...",
  "crossoverPromptText": "El umbral enlaza este mundo con otro...",
  "tags": ["dynamic:anomaly", "dynamic:bridge"],
  "requiredTags": ["bridge:portal"],
  "excludedTags": [],
  "supportsSingleWorld": true,
  "supportsCrossover": true
}
```

## Estructura de carpetas

```text
ProceduralPromptEngine.sln
├── data/
│   ├── catalog.json
│   ├── catalog.schema.json
│   └── catalog.additions.template.json
├── docs/
│   └── ARCHITECTURE.md
├── tools/
│   └── catalog_tool.py
└── src/ProceduralPromptEngine/
    ├── Domain/
    │   ├── ConstraintEntity.cs
    │   ├── GeneratedPrompt.cs
    │   └── World.cs
    ├── Engine/
    │   ├── CatalogSnapshot.cs
    │   ├── CombinationCandidate.cs
    │   ├── CompatibilityValidator.cs
    │   ├── CrossoverCombinationSpace.cs
    │   ├── DeterministicIndexCursor.cs
    │   ├── PromptEngine.cs
    │   ├── PromptRenderer.cs
    │   ├── SeedMixer.cs
    │   └── SingleWorldCombinationSpace.cs
    ├── Output/JsonLinesWriter.cs
    ├── Serialization/
    │   ├── CatalogJsonContext.cs
    │   ├── CatalogLoader.cs
    │   └── CatalogValidator.cs
    ├── Program.cs
    └── ProceduralPromptEngine.csproj
```

## Patrones y decisiones

- **Domain Model / Records:** los catálogos describen el contenido y no contienen lógica de generación.
- **Strategy por espacio combinatorio:** normal y crossover tienen decodificadores de base mixta distintos, pero comparten validación y cursor determinista.
- **Pure deterministic core:** las funciones de mezcla, permutación, decodificación y validación no consultan reloj, red, archivos ni fuentes aleatorias externas.
- **Snapshot at construction:** el motor hace una copia profunda de los arrays del catálogo; el código que conserva la referencia original no puede modificar la secuencia de un motor ya creado.
- **Streaming:** los prompts se serializan uno por uno a JSONL; no se acumula la salida completa en RAM.
- **Source-generated serialization:** `CatalogJsonContext` genera los metadatos JSON en compilación. El proyecto deshabilita el fallback de reflexión.
- **Validation at the boundary:** el catálogo se valida al cargarlo y antes de construir el motor.

## Escalado editorial

La herramienta auxiliar no inventa automáticamente cientos de personajes de calidad. Automatiza lo que sí puede automatizarse con seguridad: auditoría, combinación de lotes, control de IDs, subgéneros, etiquetas puente y seguimiento de objetivos. La escritura de los nuevos registros continúa siendo editorial; esto evita multiplicar frases por sustituciones superficiales y llamarlas contenido original.

```bash
# Ver el avance hacia 500/400/400 por mundo y 700 dinámicas globales.
python tools/catalog_tool.py progress data/catalog.json

# Auditar las etiquetas, IDs, subgéneros y mecanismos crossover.
python tools/catalog_tool.py audit data/catalog.json

# Crear un lote vacío con la estructura de los cinco mundos.
python tools/catalog_tool.py template data/catalog.json data/catalog.additions.json

# Editar data/catalog.additions.json y añadir registros cuidadosamente curados.
# Después fusionar en un archivo nuevo; el original no se sobrescribe.
python tools/catalog_tool.py merge data/catalog.json data/catalog.additions.json \
  --output data/catalog.expanded.json
```

Objetivos recomendados:

| Tipo | Objetivo |
|---|---:|
| Personajes | 500 por mundo |
| Lugares | 400 por mundo |
| Motivos | 400 por mundo |
| Dinámicas | 700 globales |

Para 700 dinámicas, cada dinámica crossover debe incluir `crossoverPromptText`, `supportsCrossover=true` y un `requiredTags` que contenga una etiqueta `bridge:*`. Antes de integrar un lote grande, conviene revisar manualmente que los `promptText` no sean meras paráfrasis y que las etiquetas representen condiciones reales de compatibilidad.

Con los objetivos completos, el límite superior bruto (suponiendo que las 700 dinámicas sean elegibles para cada modo) sería `139,720,000,000,000` índices normales y `560,000,000,000,000` índices crossover. Ambos caben holgadamente en `ulong`; la capacidad válida real será menor y dependerá de las etiquetas y de cuántas dinámicas admitan cada modo.

## Limitaciones conocidas

1. La permutación garantiza que no se repita una tupla dentro de una secuencia, no que dos semillas distintas produzcan conjuntos disjuntos.
2. La unicidad está definida por los IDs de los elementos seleccionados. El validador evita duplicar nombres y `promptText` dentro de cada colección, pero la calidad semántica sigue necesitando revisión editorial.
3. El espacio bruto es finito y se calcula con `ulong`; si un futuro catálogo excede ese límite, el motor falla al calcular la capacidad en vez de desbordarse silenciosamente. El índice de salida es `long`, por lo que no queda limitado a 2,147,483,647 registros.
4. El reparto entre mundos es proporcional a la cantidad de combinaciones válidas de cada mundo. Este ejemplo no aplica pesos porcentuales manuales como el script Python de referencia.
5. No se pudo compilar en este entorno porque no hay .NET SDK instalado. Los archivos se han revisado estáticamente y la herramienta de catálogo sí se ejecutó contra el JSON de muestra; se recomienda ejecutar `dotnet build` con .NET 10 antes de integrarlo en un proyecto existente.

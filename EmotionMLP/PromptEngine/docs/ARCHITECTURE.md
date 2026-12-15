# Notas de arquitectura

## Flujo de ejecución

`CatalogLoader` -> `CatalogValidator` -> `PromptEngine` -> cursor de índices (normal/crossover) -> decodificador de base mixta -> `CompatibilityValidator` -> `PromptRenderer` -> `JsonLinesWriter`.

El runtime es determinista. No consulta `Random`, el reloj, la red ni modelos de IA. Todo el contenido narrativo y las guías de registro lingüístico se cargan desde JSON.

## Modelo de dominio y catálogo

`World`, `Character`, `Location`, `Motive` y `Dynamic` son records. Personajes, lugares, motivos y dinámicas heredan de `ConstraintEntity` y tienen `subgenre`, `tags`, `requiredTags` y `excludedTags`. Cada mundo también define `languageGuide`, de modo que el renderer puede conservar una voz propia sin codificar reglas históricas o de género en C#.

La deserialización usa metadatos generados en compilación por `System.Text.Json Source Generation`. El proyecto deshabilita el fallback basado en reflexión. Al construir el motor se copian profundamente los arrays del catálogo para impedir que una referencia externa altere silenciosamente una secuencia ya iniciada.

## Identidad de combinaciones y base mixta

Una combinación normal es `(world, characterA, characterB, location, motive, dynamic)`. El orden de los personajes importa, pero A y B deben ser distintos. El decodificador utiliza una base comprimida de pares de tamaño `n * (n - 1)`, por lo que no crea combinaciones A=B.

Una combinación crossover es `(primaryWorld, secondaryWorld, characterA, characterB, primaryLocation, primaryMotive, crossoverDynamic)`. Los mundos son distintos y ordenados; A pertenece al mundo principal y B al secundario. El lugar y el motivo permanecen vinculados al mundo principal, mientras que la dinámica explica explícitamente el encuentro. La etiqueta de puente debe aportarla el lugar seleccionado, no un personaje o motivo por accidente.

No se materializa el producto cartesiano. Cada modo utiliza un espacio plano de índices y decodifica cada índice a una combinación candidata.

## Permutación determinista y unicidad

Para un espacio bruto de tamaño `N`, el cursor produce:

`P(i) = (a * i + b) mod N`

`a` se selecciona de modo que `gcd(a, N) = 1`. Por tanto, la transformación es una permutación de `[0, N)`. La multiplicación usa `UInt128` para evitar el desbordamiento intermedio. La semilla controla `a` y `b` mediante una función SplitMix64 fija; no depende de `System.Random` ni de la aleatorización de hashes del runtime.

Las candidatas incompatibles se descartan, nunca se devuelven al cursor. Como el cursor no visita un índice bruto dos veces, una tupla válida de IDs no puede emitirse dos veces antes de agotar el espacio de ese modo. La validación del catálogo también rechaza nombres y `promptText` repetidos dentro de cada colección de mundo, así como textos dinámicos/crossover duplicados, para reducir el riesgo de que IDs diferentes produzcan prosa idéntica.

La garantía se aplica a una secuencia de semilla. Semillas diferentes pueden reordenar y solaparse sobre el mismo espacio finito; no son universos disjuntos.

## Semántica de coherencia

Los `requiredTags` de una entidad seleccionada deben estar aportados por el contexto del mundo o por otra entidad seleccionada. Una entidad no puede satisfacer sus propios requisitos. Las etiquetas excluidas deben estar ausentes del contexto de mundo y de las demás entidades seleccionadas. El `subgenre` de una entidad debe estar declarado por su mundo. Una dinámica puede utilizar el subgénero especial `transversal` o uno concreto declarado; en un crossover, un subgénero concreto debe existir en ambos mundos.

Una dinámica crossover debe:

- declarar `supportsCrossover=true`;
- proporcionar `crossoverPromptText`;
- requerir al menos una etiqueta `bridge:*`;
- tener al menos un lugar compatible en cada mundo que aporte todas sus etiquetas de puente.

Durante la generación, el lugar principal seleccionado debe proporcionar todas las etiquetas de puente de la dinámica elegida.

## Proporción crossover exacta del 20%

Se utiliza una secuencia determinista independiente para cada modo. Para cualquier cantidad solicitada divisible entre cinco, una de cada cinco posiciones globales usa el cursor crossover. La fase se deriva de la semilla. Así, 1,500,000 prompts contienen exactamente 1,200,000 normales y 300,000 crossovers.

`GenerateRange(seed, startIndex, count)` permite generar fragmentos contiguos. La cantidad de cada fragmento también debe ser divisible entre cinco. Para reanudar en un índice distinto de cero, la implementación actual reproduce determinísticamente las selecciones anteriores para reconstruir ambos cursores. Es simple y correcto, pero el coste de reanudación crece con `startIndex`; para la exportación completa más rápida, conviene una sola ejecución ininterrumpida.

## Streaming y archivos

`JsonLinesWriter` escribe un objeto JSON por línea mediante los metadatos generados por el source generator, en UTF-8 sin BOM. Usa un archivo temporal y sustituye el destino solo cuando termina la generación. Así evita retener millones de objetos en memoria y evita dejar un archivo parcial que parezca completo.

## Escalado editorial

El catálogo es deliberadamente editorial. `tools/catalog_tool.py` audita IDs, etiquetas, subgéneros, puentes y objetivos; también puede crear plantillas de ampliación y fusionar lotes revisados. No fabrica texto masivo cambiando nombres dentro de plantillas, porque eso inflaría el recuento sin aportar originalidad significativa.

Con los objetivos de 500 personajes, 400 lugares, 400 motivos por mundo y 700 dinámicas, el límite superior bruto teórico (si todas las dinámicas fueran válidas para ambos modos) es de aproximadamente `1.3972e14` índices normales y `5.6e14` crossover. Ambos valores quedan muy por debajo del máximo de `ulong`.

## Limitaciones y supuestos

- La unicidad se define por la tupla de IDs seleccionados dentro de una secuencia. La revisión semántica de originalidad sigue siendo editorial.
- Semillas diferentes pueden compartir combinaciones.
- El reparto entre mundos es proporcional al número de combinaciones válidas de cada mundo. No se aplica un peso porcentual manual como en el script Python de referencia.
- El runtime no contiene dependencias NuGet externas ni llamadas a servicios.
- El proyecto requiere .NET SDK 10. Si el entorno de desarrollo no tiene ese SDK, no podrá compilarse allí; la verificación del catálogo y de la herramienta auxiliar no sustituye una compilación real de C#.

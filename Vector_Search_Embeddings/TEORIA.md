# 🎯 Embeddings y Vector Database (Azure AI Search)

> **📖 Resumen:** Aprende a transformar texto en vectores con Azure OpenAI y almacenarlos en Azure AI Search para realizar búsquedas semánticas inteligentes. Fundamentos esenciales para implementar RAG.

---

## 📑 Índice

- [**1. ¿Por qué necesitamos embeddings?**](#-1-introducción-por-qué-necesitamos-embeddings-y-vector-databases) - El problema y la solución 
- [**2. Embeddings con Azure OpenAI**](#-2-embeddings-con-azure-openai-lo-esencial) - Generación práctica de vectores 
- [**3. Azure AI Search: Tu Vector Database**](#️-3-azure-ai-search-tu-vector-database) - Classic vs Agentic 
- [**4. Componentes y Arquitectura**](#-4-componentes-y-arquitectura-index-indexers-y-skillsets) - Index, indexers y skillsets 
- [**5. Tipos de búsqueda**](#-5-tipos-de-búsqueda)
  - [**5.1 Keyword Search**](#51-keyword-search)
  - [**5.2 Semantic Search (Semantic Ranking)**](#52-semantic-search-semantic-ranking)
  - [**5.3 Vector Search**](#53-vector-search)
  - [**5.4 Búsquedas híbridas**](#54-búsquedas-híbridas)
- [**6. Escalar la solución**](#-6-escalar-la-solución)

---

## 🎯 1. INTRODUCCIÓN: ¿Por qué necesitamos embeddings y vector databases?

> 💡 **Contexto:** La búsqueda tradicional por palabras clave tiene limitaciones importantes que los embeddings resuelven de forma elegante.

### 🔴 El Problema de la Búsqueda Tradicional

Imagina que tienes un documento que habla sobre **"perros"** y un usuario busca **"caninos"**. La búsqueda tradicional por palabras clave **NO encontrará el documento** porque las palabras son diferentes, aunque el significado es el mismo.

```markdown
❌ Búsqueda tradicional (keyword):
   Query: "caninos"
   Documento: "Los perros son animales leales"
   Resultado: NO MATCH (palabras diferentes)
```

### ✅ La Solución: Embeddings y Búsqueda Semántica

Los **embeddings** convierten texto en vectores numéricos que capturan el **significado semántico**. Textos con significados similares tendrán vectores cercanos en el espacio vectorial.

```markdown
✅ Búsqueda semántica (embeddings):
   Query: "caninos" → [0.234, 0.891, -0.123, ...]
   Documento: "Los perros son animales leales" → [0.241, 0.887, -0.119, ...]
   Resultado: MATCH (vectores similares = significados similares)
```

### 📋 Casos de Uso Reales

| Caso de Uso | ¿Por qué Embeddings? |
|-------------|---------------------|
| **🤖 Chatbots Inteligentes** | Buscar información relevante en tu documentación para responder preguntas |
| **📚 Búsqueda Documental** | Encontrar documentos por concepto, no solo por palabras exactas |
| **🌍 Búsqueda Multilingüe** | "dog" (inglés) encuentra "perro" (español) sin traducción |
| **🖼️ Búsqueda Multimodal** | Buscar imágenes con texto o viceversa |
| **💡 Sistemas de Recomendación** | Sugerir contenido similar basándose en significado |

---

## 🔢 2. EMBEDDINGS CON AZURE OPENAI: Lo Esencial

> 💡 **Nota:** Los embeddings son vectores de números flotantes que representan el significado de un texto.

### 1️⃣ ¿Qué modelo de embeddings usar?

Azure OpenAI ofrece varios modelos de embeddings. Aquí está la guía práctica:

| Modelo | Dimensiones | Cuándo Usarlo | 💡 |
|--------|------------|---------------|-----|
| **text-embedding-ada-002** | 1536 (fijo) | Modelo probado y estable | 🟢 Recomendado para empezar |
| **text-embedding-3-small** | 512 - 1536 | Más eficiente, menor costo | ⚡ Buena relación calidad/precio |
| **text-embedding-3-large** | 256 - 3072 | Máxima precisión | 🎯 Para casos que requieren máxima calidad |

> **🎯 Regla práctica:** Comienza con **text-embedding-3-small** (1536 dimensiones). Es eficiente y ofrece excelente calidad.

---

### 2️⃣ Cómo Generar Embeddings (Código Práctico)

#### 🐍 Ejemplo en Python

```python
from openai import AzureOpenAI

# Configurar el cliente
client = AzureOpenAI(
    api_key="TU-API-KEY",
    api_version="2024-02-01",
    azure_endpoint="https://TU-RECURSO.openai.azure.com"
)

# Generar embedding para un texto
text = "Los perros son animales leales y cariñosos"

response = client.embeddings.create(
    input=text,
    model="text-embedding-3-small"  # Tu deployment name
)

# Obtener el vector
embedding = response.data[0].embedding
print(f"Dimensiones: {len(embedding)}")  # Output: 1536
print(f"Primeros 5 valores: {embedding[:5]}")
# Output: [0.0234, -0.1891, 0.4123, -0.0567, 0.2341]
```

**💡 Explicación:**
- El texto se convierte en un array de 1536 números flotantes
- Cada número representa una "característica semántica" del texto
- Textos similares tendrán valores similares en sus vectores
---

### 3️⃣ Similitud Coseno: ¿Cómo se Miden las Similitudes?

La **similitud coseno** mide el ángulo entre dos vectores. Valores cercanos a 1 = muy similares, cercanos a 0 = diferentes.

```python
import numpy as np

def cosine_similarity(vec1, vec2):
    """Calcula similitud coseno entre dos vectores"""
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    return dot_product / (norm1 * norm2)

# Ejemplo
texto1 = "Los perros son leales"
texto2 = "Los caninos son fieles"
texto3 = "El clima está soleado"

# (Asumiendo que ya generaste los embeddings)
similarity_12 = cosine_similarity(embedding1, embedding2)  # ~0.92 (muy similar)
similarity_13 = cosine_similarity(embedding1, embedding3)  # ~0.15 (diferentes)
```

**Métricas de similitud en Azure:**
- **cosine**: Para Azure OpenAI (más común) ✅
- **dotProduct**: Producto punto
- **euclidean**: Distancia euclidiana
- **hamming**: Para datos binarios

Ver el notebook de [embeddings.ipynb](embeddings.ipynb) para más ejemplos prácticos

---

## 🗄️ 3. AZURE AI SEARCH: Tu Vector Database

> 💡 **Contexto:** Azure AI Search es un servicio **gestionado** que conecta tus datos con IA. Puedes usarlo como motor de búsqueda “clásico” y como base para RAG. En **nuestro caso**, nos centramos en **classic search** (RAG clásico) por ser más **predecible** y de **baja latencia**.

### 📌 ¿Qué es Azure AI Search (en una frase)?

Es un servicio que te permite **indexar contenido** (texto y/o vectores) y luego **consultarlo** con:
- ✅ Keyword / full-text search
- ✅ Vector search
- ✅ Hybrid search
- ✅ Semantic ranker (reranking)

---

### 🏗️ Arquitectura (Classic search): Indexing + Querying

> **Idea clave:** classic search es un modelo **index-first**: primero construyes un **índice**, luego haces **queries** rápidas sobre ese índice.

```mermaid
flowchart LR
  DS[Data sources] -->|Indexing| IDX[Search index]
  APP[App client] -->|Querying request| IDX
  IDX -->|Results| APP
```

#### 1) 🔄 Indexing (ingestión)

**Objetivo:** convertir tu contenido en **documentos JSON** dentro del índice.

- El texto se tokeniza y se guarda en un **inverted index** (para búsquedas por término).
- Los embeddings se guardan en un **vector index** (para similitud semántica).
- Puedes enriquecer el contenido durante el indexing (chunking, embeddings, etc.).

**Cómo metes los datos (2 opciones):**

| Método | Qué haces | Cuándo conviene |
|---|---|---|
| **Push** | Tu app sube JSON al índice | Sin fuente soportada, o sincronización “near real time” |
| **Pull** | Un **indexer** extrae de la fuente y lo serializa a JSON | Fuentes soportadas (Blob, Cosmos, etc.) y automatización |

> 📝 Nota: Azure AI Search **solo indexa documentos JSON** (aunque tu origen sea PDF/HTML/etc.).

#### 2) 🔎 Querying (búsqueda)

**Objetivo:** enviar una consulta al servicio y recibir resultados rankeados.

- Cada query apunta a **un índice** (definido por un esquema).
- No hay “planificación” con LLM: es **1 request → 1 response**.

> 💡 A nivel conceptual se separa “indexing engine” y “query engine”, pero en el servicio es el **mismo componente** operando en lectura/escritura.

---

### 🧩 Componentes principales (lo mínimo para entender el sistema)

| Componente | Rol en el flujo |
|---|---|
| **🗂️ Search index** | Donde viven los documentos (texto + vectores) y se ejecutan las queries |
| **🔄 Indexer** | Automatiza el **pull** desde fuentes soportadas |
| **🛠️ Skillset** | Enrichment: chunking, extracción, generación de embeddings, etc. |

---

### 🔎 Classic search vs Agentic retrieval

| Aspecto | Classic search | Agentic retrieval |
|---|---|---|
| **Flujo** | 1 query → 1 índice → 1 respuesta | Plan → subqueries → merge → respuesta |
| **Qué optimiza** | Predictibilidad y latencia | Preguntas complejas y multi-fuente |
| **Salida típica** | Resultados/documentos | Respuesta sintetizada + referencias |

> 🔔 **Resumen:** classic = “busca en mi índice”; agentic = “decide cómo buscar y con qué fuentes” (ideal para RAG más agéntico).

---

## 🧩 4. COMPONENTES Y ARQUITECTURA: Index, Indexers y Skillsets

> 💡 **Idea clave:** Azure AI Search no es “solo un vector DB”. Es un motor de búsqueda (texto + vectores) con un **pipeline de indexación** (ingesta/enrichment) y un **motor de consulta** (keyword/semantic/vector/hybrid).

### 🗺️ Arquitectura (Indexer + Skillset → Index)

```mermaid
flowchart LR
  DS["Data source<br>Blob, SQL, Cosmos, ..."] --> IDXER["Indexer<br>pull/crawler"]
  IDXER --> FM["Field mappings<br>campo a campo<br>raw to index"]
  FM --> IDX["Search Index<br>texto + vectores"]
  IDXER --> SDOC["/document<br>raw content"]
  SDOC --> SK["Skillset<br>skills"]
  SK --> TREE["Enriched document tree<br>in-memory"]
  TREE --> OFM["Output field mappings<br>nodos to campos del índice"]
  OFM --> IDX
```

- **Field mappings**: copian contenido “tal cual” desde el origen al índice.
- **Output field mappings**: copian al índice lo que las *skills* generan en memoria (nodos del *enriched document tree*).

---

### 1️⃣ Index (Search index)

Un **índice** es el “contenedor” que vive dentro de tu servicio de Azure AI Search: define un **esquema** (campos + comportamiento) y almacena **documentos** (≈ filas) para responder consultas en milisegundos.

- **Cómo se crea**: lo defines primero (Portal / REST / SDK) y luego lo rellenas con documentos (push) o con un indexer (pull).
- **Qué forma tiene**: un JSON con `name` y una lista de `fields`.

Ejemplo mínimo (esquema):

```json
{
  "name": "mi-index",
  "fields": [
    { "name": "id", "type": "Edm.String", "key": true },
    { "name": "content", "type": "Edm.String", "searchable": true, "retrievable": true }
  ]
}
```

#### 🔍 Índice de búsqueda vs índice vectorial

- **Search index**: el índice “normal” donde guardas texto/metadatos y haces keyword/filters.
- **Vector index**: *no es otro recurso aparte*; aparece cuando en tu **search index** defines **campos vectoriales** **y** una **configuración `vectorSearch`** (algoritmos/perfiles). Texto y vectores **coexisten** en el mismo índice.

✅ **Importante:** el campo vectorial referencia un **perfil** (`vectorSearchProfile`) que debe existir en `vectorSearch.profiles`.

Ejemplo de campo vectorial:

```json
{
  "name": "contentVector",
  "type": "Collection(Edm.Single)",
  "searchable": true,
  "retrievable": true,
  "dimensions": 1536,
  "vectorSearchProfile": "my-vector-profile"
}
```

Ejemplo mínimo de **configuración vectorSearch** (en el mismo índice):

```json
"vectorSearch": {
  "algorithms": [
    {
      "name": "hnsw-cosine",
      "kind": "hnsw",
      "hnswParameters": {
        "metric": "cosine"
      }
    }
  ],
  "profiles": [
    {
      "name": "my-vector-profile",
      "algorithm": "hnsw-cosine"
    }
  ]
}
```

> Nota: `vectorSearch` también puede incluir **compressions** (cuantización) opcionales.

📚 Referencias:
- Índice (conceptos): https://learn.microsoft.com/es-es/azure/search/search-what-is-an-index
- Crear índice: https://learn.microsoft.com/es-es/azure/search/search-how-to-create-search-index?tabs=portal
- Vector store / índice vectorial: https://learn.microsoft.com/es-es/azure/search/vector-store
- Crear índice vectorial: https://learn.microsoft.com/es-es/azure/search/vector-search-how-to-create-index?tabs=push%2Cportal-check-index
- Configurar `vectorSearch`: https://learn.microsoft.com/es-es/azure/search/vector-search-how-to-create-index?tabs=push%2Cportal-check-index#add-a-vector-search-configuration

---

### 2️⃣ Indexer

Un **indexer** es un “crawler” gestionado que **extrae (pull)** datos de orígenes soportados y los **carga en un índice** usando mappings.

- **Para qué sirve**: automatizar ingesta + scheduling + (opcional) enriquecimiento con skillsets.
- **Cómo se crea** (mental model):
  1) creas un **data source**
  2) creas el **index**
  3) (opcional) creas el **skillset**
  4) creas el **indexer** apuntando a data source + index (+ skillset)

📚 Referencias:
- Overview: https://learn.microsoft.com/es-es/azure/search/search-indexer-overview
- Crear indexers: https://learn.microsoft.com/es-es/azure/search/search-how-to-create-indexers?tabs=portal

---

### 3️⃣ Skillset

Un **skillset** es un objeto reutilizable que se **adjunta a un indexer** para ejecutar *skills* durante la indexación (OCR, chunking, extracción, embeddings, etc.).

- **Para qué sirve**: transformar contenido *raw* en contenido enriquecido (nodos) antes de guardarlo en el índice.
- **Cómo funciona**: las skills leen/escriben sobre un **enriched document tree** en memoria; luego lo mapeas al índice con **output field mappings**.

#### 🧪 Ejemplo mínimo (cómo se “declara” un skillset)

> La idea es ver la **forma**: `skills[]` + `context` + `inputs` + `outputs`.

```json
{
  "name": "mi-skillset",
  "description": "Ejemplo: chunking básico",
  "skills": [
    {
      "@odata.type": "#Microsoft.Skills.Text.SplitSkill",
      "name": "#split",
      "context": "/document",
      "textSplitMode": "pages",
      "maximumPageLength": 1000,
      "inputs": [
        { "name": "text", "source": "/document/content" }
      ],
      "outputs": [
        { "name": "textItems", "targetName": "chunks" }
      ]
    }
  ]
}
```

👉 Después, en el **indexer**, usas **output field mappings** para llevar nodos como `"/document/chunks/*"` a campos del índice.

📚 Referencia:
- Skillsets: https://learn.microsoft.com/en-us/azure/search/cognitive-search-working-with-skillsets

---

## 🔎 5. Tipos de búsqueda

En Azure AI Search no hay “un único tipo de búsqueda”. En la práctica, tienes **varias estrategias de recuperación** y las combinas según el problema:

- **Keyword / full-text**: precisión por términos (BM25 sobre inverted index).
- **Semantic ranking**: *reranking* (L2) para mejorar la relevancia de un resultado inicial.
- **Vector search**: similitud por embeddings (kNN sobre índices vectoriales).
- **Hybrid search**: ejecuta **texto + vector** en paralelo y fusiona resultados (RRF).

> 🎯 Regla práctica: para RAG, lo más habitual es **Hybrid + (opcional) Semantic ranker**.

---

### 5.1 Keyword Search

La búsqueda “clásica” se basa en un **inverted index**: el motor tokeniza el texto y crea una estructura para encontrar documentos que contengan **términos** (o frases) similares a tu query.

A muy alto nivel, una query full-text pasa por estas fases (Lucene):
1) **Parsing** (interpreta operadores y construye el árbol de consulta)
2) **Lexical analysis** (analyzers: normalización, stopwords, stemming, etc.)
3) **Document matching** (encuentra candidatos)
4) **Scoring** (rankea, típicamente con BM25)

📚 Referencia: https://learn.microsoft.com/en-us/azure/search/search-lucene-query-architecture

---

### 5.2 Semantic Search (Semantic Ranking)

En Azure AI Search, “semantic search” normalmente se refiere a **Semantic Ranker**: un componente que **reordena** (rerank) los **top N** resultados iniciales (BM25 para texto o RRF para hybrid) usando modelos de comprensión de lenguaje.

**Qué te aporta (3 cosas típicas):**
- **@search.rerankerScore**: una nueva puntuación semántica (0 a 4) para reordenar.
- **Captions**: extractos *verbatim* del documento que resumen por qué es relevante.
- **Answers** (opcional): respuestas extractivas cuando la query “parece pregunta”.

#### ✅ Requisitos para usar Semantic Ranker

1) **Tener Semantic Ranker habilitado** en el servicio.
2) Definir una **Semantic Configuration** en el índice.
3) En la query, indicar `queryType: "semantic"` (o usar `semanticQuery`, según API) y la `semanticConfiguration`.

📚 Docs:
- Overview: https://learn.microsoft.com/en-us/azure/search/semantic-search-overview
- Configurar semantic configuration: https://learn.microsoft.com/en-us/azure/search/semantic-how-to-configure
- Cómo lanzar la query semántica: https://learn.microsoft.com/en-us/azure/search/semantic-how-to-query-request

#### 🔧 Semantic Configuration (a fondo)

Una **semantic configuration** es, literalmente, “qué campos del índice alimentan al semantic ranker”. Se define en el índice bajo `"semantic"`:
- **Title field**: un string corto (idealmente < 25 palabras).
- **Content fields**: texto largo/descriptivo (lo más importante).
- **Keyword fields**: tags/categorías/keywords.

**Reglas importantes:**
- Los campos deben ser **searchable** y **retrievable**.
- Deben ser strings: `Edm.String`, `Collection(Edm.String)` o subcampos string en `Edm.ComplexType`.
- El **orden importa** (campos “prioritarios” antes) porque hay límites de tokens y puede truncar.

Ejemplo (fragmento de índice):

```json
"semantic": {
  "configurations": [
    {
      "name": "my-semantic-config",
      "prioritizedFields": {
        "titleField": { "fieldName": "title" },
        "prioritizedContentFields": [
          { "fieldName": "content" },
          { "fieldName": "chunk" }
        ],
        "prioritizedKeywordsFields": [
          { "fieldName": "tags" },
          { "fieldName": "category" }
        ]
      }
    }
  ]
}
```

#### 🧪 Ejemplo de query con semantic ranking (+ captions y answers)

```json
POST https://<service>.search.windows.net/indexes/<index>/docs/search?api-version=2025-09-01
{
  "search": "¿Qué es el semantic ranker y cómo mejora la relevancia?",
  "count": true,
  "queryType": "semantic",
  "semanticConfiguration": "my-semantic-config",
  "captions": "extractive|highlight-true",
  "answers": "extractive|count-3",
  "select": "id,title,content,tags",
  "top": 5
}
```

📌 En la respuesta verás cosas como:
- `@search.rerankerScore`
- `@search.captions` (con highlights)
- `@search.answers` (si aplica)

Ejemplo de referencia (notebook): https://github.com/Azure-Samples/azure-search-python-samples/blob/main/Quickstart-Semantic-Ranking/semantic-ranking-quickstart.ipynb

---

### 5.3 Vector Search

La **vector search** compara **embeddings** (vectores) y devuelve los **k vecinos más cercanos** (*kNN*). En Azure AI Search se apoya en índices vectoriales (por ejemplo, HNSW) definidos en el propio índice.

📚 Docs:
- Overview: https://learn.microsoft.com/en-us/azure/search/vector-search-overview

#### 🧪 Cómo se hace una vector query

Primero necesitas un embedding de tu query (idealmente con **el mismo modelo** usado para vectorizar tus documentos). Después envías una query con `vectorQueries`:

```json
POST https://<service>.search.windows.net/indexes/<index>/docs/search?api-version=2025-09-01
{
  "count": true,
  "select": "id,title,content",
  "vectorQueries": [
    {
      "kind": "vector",
      "vector": [<embedding[]>],
      "fields": "contentVector",
      "k": 5
    }
  ],
  "top": 5
}
```

📌 Nota: `k` controla cuántos vecinos se recuperan por similitud; `top` controla cuántos resultados devuelves tras el merge/ranking final (en vector puro suelen coincidir).

Ejemplo de referencia (notebook): https://github.com/Azure-Samples/azure-search-python-samples/blob/main/Quickstart-Vector-Search/vector-search-quickstart.ipynb

#### ➕ Cómo añadir un vectorizer (query-time vectorization)

Un **vectorizer** permite enviar **texto plano** y que Azure AI Search lo convierta a vector **durante la query** (integrated vectorization). Se define en el índice y se conecta a un modelo (por ejemplo, Azure OpenAI).

📚 Doc: https://learn.microsoft.com/en-us/azure/search/vector-search-how-to-configure-vectorizer

Ejemplo (fragmento de `vectorSearch` en el índice):

```json
"vectorSearch": {
  "algorithms": [
    {
      "name": "hnsw-cosine",
      "kind": "hnsw",
      "hnswParameters": { "metric": "cosine" }
    }
  ],
  "profiles": [
    {
      "name": "my-vector-profile",
      "algorithm": "hnsw-cosine",
      "vectorizer": "my-aoai-vectorizer"
    }
  ],
  "vectorizers": [
    {
      "name": "my-aoai-vectorizer",
      "kind": "azureOpenAI",
      "azureOpenAIParameters": {
        "resourceUri": "https://<tu-aoai>.openai.azure.com",
        "deploymentId": "text-embedding-3-small",
        "modelName": "text-embedding-3-small"
      }
    }
  ]
}
```

Una vez tengas vectorizer, puedes hacer una vector query **con texto** (en vez de pasar el array de floats):

```json
{
  "vectorQueries": [
    {
      "kind": "text",
      "text": "hoteles históricos cerca de restaurantes",
      "fields": "contentVector",
      "k": 5
    }
  ],
  "top": 5
}
```

---

### 5.4 Búsquedas híbridas

La **hybrid search** combina **keyword/full-text** (`search`) + **vector search** (`vectorQueries`) en **una sola request**:
- Ambas búsquedas se ejecutan en paralelo.
- Los resultados se **fusionan** con **RRF (Reciprocal Rank Fusion)**.

📚 Docs:
- Overview: https://learn.microsoft.com/en-us/azure/search/hybrid-search-overview
- How-to query: https://learn.microsoft.com/en-us/azure/search/hybrid-search-how-to-query

Ejemplo de hybrid (texto + vector en la misma query):

```json
POST https://<service>.search.windows.net/indexes/<index>/docs/search?api-version=2025-09-01
{
  "search": "historic hotel walk to restaurants and shopping",
  "select": "id,title,content",
  "top": 10,
  "vectorQueries": [
    {
      "kind": "vector",
      "vector": [<embedding[]>],
      "fields": "contentVector",
      "k": 50
    }
  ]
}
```

#### ⭐ Semantic hybrid search (semantic query + vector)

Si además activas semantic ranking, obtienes **semantic reranking** sobre resultados fusionados (suele ser el “combo ganador” en relevancia):

```json
{
  "search": "historic hotel walk to restaurants and shopping",
  "queryType": "semantic",
  "semanticConfiguration": "my-semantic-config",
  "captions": "extractive|highlight-true",
  "answers": "extractive|count-3",
  "top": 10,
  "vectorQueries": [
    {
      "kind": "vector",
      "vector": [<embedding[]>],
      "fields": "contentVector",
      "k": 50
    }
  ]
}
```

📚 Ejemplo oficial (semantic hybrid): https://learn.microsoft.com/en-us/azure/search/hybrid-search-how-to-query?tabs=portal#example-semantic-hybrid-search

---

## 📈 6. Escalar la solución

Cuando tu solución pasa de “demo” a “producción”, el cuello de botella suele ser **cómputo y capacidad** del servicio de búsqueda: cuántas queries por segundo puedes servir, cuánto tarda en indexar, y cuánta información cabe.

Azure AI Search escala con dos “ruedas” que puedes subir o bajar:
- **Réplicas (Replicas)**: copias del motor para **atender más queries** y mejorar disponibilidad.
- **Particiones (Partitions)**: unidades de **almacenamiento + I/O** donde se “parte” el índice.

📚 Referencia oficial (capacity planning): https://learn.microsoft.com/en-us/azure/search/search-capacity-planning

---

### 6.1 El modelo de cómputo (Search Units)

La capacidad se mide en **Search Units (SU)**:

> **SU = Réplicas (R) × Particiones (P)**

- Es la unidad de **capacidad** y también la unidad de **facturación**.
- Ejemplo: `1R × 1P = 1 SU` (configuración mínima).
- Ejemplo: `2R × 2P = 4 SU` (doblas por dos lados → el coste/capacidad sube “en cuadrado”).

```mermaid
flowchart LR
  Q[Queries] --> LB[Load balancer]
  LB --> R1[Replica 1]
  LB --> R2[Replica 2]

  subgraph P[Partitioning]
    P1[(Partition 1: slice del índice)]
    P2[(Partition 2: slice del índice)]
  end

  R1 --- P1
  R1 --- P2
  R2 --- P1
  R2 --- P2
```

> 💡 Idea clave: cada **réplica** tiene acceso a todas las **particiones** (porque el índice está “troceado” en P y replicado R veces).

---

### 6.2 Réplicas: más throughput de consulta + más disponibilidad

Piensa en una réplica como “**otro motor igual**” sirviendo consultas.

**Cuándo subir réplicas (típico):**
- Esperas **mucho volumen de queries** (más concurrencia).
- Quieres **alta disponibilidad** (por SLA/robustez).
- Ves síntomas como más **HTTP 503** (service unavailable) en picos.

**Qué ganas:**
- Más capacidad de atender consultas en paralelo.
- Más resiliencia ante actualizaciones internas del servicio.

---

### 6.3 Particiones: más almacenamiento + más I/O (indexación)

Una partición es “**una porción física del índice**”: si tienes 3 particiones, el índice se divide en **tercios**.

**Cuándo subir particiones (típico):**
- Tu índice **crece** (necesitas más almacenamiento).
- La **indexación** se vuelve pesada (muchos documentos, refresh/rebuild, pipelines con chunking/vectorización, etc.).
- Ves síntomas como más **HTTP 429** (too many requests) que, entre otros motivos, puede indicar falta de recursos/capacidad.

**Qué ganas:**
- Más capacidad de almacenamiento.
- Más “ancho de banda” de lectura/escritura para operaciones intensivas de indexación.

---

### 6.4 Importante: queries e indexación compiten por recursos

Azure AI Search **no ejecuta indexación “en background”** separada de las queries: todo ocurre dentro del mismo servicio.

Consecuencias prácticas:
- Si indexas fuerte durante horas punta, puedes degradar latencia de consultas.
- Un patrón común es **programar indexación** (o rebuilds) en franjas con menos tráfico.

---

### 6.5 ¿Qué escalo: réplicas o particiones? (guía rápida)

| Si tu problema es… | Suele ayudar más… | Por qué |
|---|---|---|
| Más usuarios / más QPS / más concurrencia | **Réplicas** | Balanceas queries entre copias del índice |
| Índice más grande (texto + vectores) | **Particiones** | Necesitas más almacenamiento |
| Indexación lenta o muy pesada | **Particiones** (y/o subir tier) | Más I/O y capacidad para writes |
| Índice grande + queries complejas (hybrid, semantic) | **Particiones + Réplicas** | A más particiones, normalmente también necesitas más réplicas para mantener throughput |

> 🎯 Heurística del propio doc: en muchas apps de búsqueda, sueles necesitar **más réplicas que particiones**, porque la carga suele estar sesgada a consultas.

---

### 6.6 Operativa: escalar lleva tiempo (y cuesta)

- Cambiar capacidad **no es instantáneo**: puede tardar desde minutos hasta **~1 hora o más** dependiendo del tamaño.
- La operación ocurre en segundo plano: el servicio sigue operativo, pero conviene planificar el cambio.
- Como **SU = R × P**, subir “un poco” por los dos lados puede multiplicar el coste rápidamente.

---

✅ Con esto, ya puedes razonar “como un ingeniero de plataforma”:
- **R** para atender más consultas.
- **P** para más almacenamiento y mejor indexación.
- Y si tu solución usa **vector + hybrid + semantic**, asume que el consumo de cómputo será mayor y valida con pruebas.

---

## ✅ Mejores Prácticas Generales

| Práctica | Recomendación | Beneficio |
|----------|---------------|-----------|
| **🎯 Usa Hybrid Search** | Combina vector + keyword siempre | Mejor relevancia que solo vectores |
| **🚀 Activa Semantic Ranker** | Para búsquedas en lenguaje natural | Reordenamiento inteligente automático |
| **📊 Metadata útil** | Incluye título, fecha, fuente, tags | Mejora filtrado y relevancia |
| **🔄 Vectorización Integrada** | Para producción con datos en Azure | Menos código, más robusto |
| **💾 Top-k pequeño** | k=5-10 para resultados finales | Evita overhead innecesario |
| **🔑 Cosine similarity** | Para Azure OpenAI embeddings | Métrica estándar y probada |
| **🎛️ HNSW algorithm** | Para índices en producción | Velocidad + precisión óptimas |

---

## 📚 Referencias Oficiales de Microsoft

| Categoría | Recurso | Enlace |
|-----------|---------|--------|
| **📖 Embeddings** | Understand Embeddings | [Microsoft Learn](https://learn.microsoft.com/en-us/azure/ai-services/openai/concepts/understand-embeddings) |
| **🔢 Generar Embeddings** | How to Generate Embeddings | [Microsoft Learn](https://learn.microsoft.com/en-us/azure/ai-services/openai/how-to/embeddings) |
| **🗄️ Azure AI Search** | What is Azure AI Search? | [Microsoft Learn](https://learn.microsoft.com/en-us/azure/search/search-what-is-azure-search) |
| **🔍 Vector Search** | Vector Search Overview | [Microsoft Learn](https://learn.microsoft.com/en-us/azure/search/vector-search-overview) |
| **⚡ Hybrid Search** | Hybrid Search Overview | [Microsoft Learn](https://learn.microsoft.com/en-us/azure/search/hybrid-search-overview) |
| **🚀 Semantic Ranker** | Semantic Ranking Overview | [Microsoft Learn](https://learn.microsoft.com/en-us/azure/search/semantic-search-overview) |
| **🛠️ Crear Índice** | How to Create Vector Index | [Microsoft Learn](https://learn.microsoft.com/en-us/azure/search/vector-search-how-to-create-index) |
| **🤖 Vectorización Integrada** | Integrated Vectorization | [Microsoft Learn](https://learn.microsoft.com/en-us/azure/search/vector-search-integrated-vectorization) |
| **✂️ Chunking** | How to Chunk Documents | [Microsoft Learn](https://learn.microsoft.com/en-us/azure/search/vector-search-how-to-chunk-documents) |
| **💻 Samples GitHub** | Azure Search Vector Samples | [GitHub Repo](https://github.com/Azure-Samples/azure-search-vector-samples) |

---

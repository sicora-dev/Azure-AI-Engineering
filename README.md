# Azure AI Engineering ☁️

Colección de scripts y notebooks enfocados en operaciones avanzadas sobre el ecosistema de IA de Microsoft Azure (Azure OpenAI & Azure AI Search). 

## 🎯 Objetivos del Repositorio

* **Fine-Tuning:** Ejercitar la adaptación de modelos fundacionales mediante la API de fine-tuning utilizando datasets curados en formato JSONL.
* **Vector Search:** Desplegar y consultar índices vectoriales en Azure AI Search, comparando búsquedas híbridas, puramente vectoriales y semánticas.

## 🗂️ Estructura

- **`OpenAI_FineTuning/`**: 
  - Scripts de preparación de datos (`stored_completions`).
  - Notebook principal de ciclo de vida de Fine-Tuning: subida de archivos, ejecución de jobs, y evaluación visual de métricas de convergencia.
- **`Vector_Search_Embeddings/`**: 
  - Scripts para ingesta de datos con SDKs de Azure.
  - Implementación de un flujo RAG básico utilizando los perfiles de búsqueda vectorial pre-configurados en Azure.

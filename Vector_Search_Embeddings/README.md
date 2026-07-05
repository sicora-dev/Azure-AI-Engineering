# Embeddings y Vector Database

Este tema cubre los fundamentos de embeddings (vectorización de texto) y bases de datos vectoriales, componentes esenciales para implementar búsqueda semántica y sistemas RAG. A continuación encontrarás recursos teóricos y prácticos para dominar estas tecnologías.

## 📖 Contenido Disponible

### 📘 Teoría

Guía de referencia rápida con conceptos clave sobre embeddings, modelos de vectorización, bases de datos vectoriales y técnicas de búsqueda semántica.

➡️ **[Ver guía teórica](./TEORIA.md)**

**Contenido incluido:**
- 🔢 ¿Qué son los embeddings?
- 🧠 Modelos de embedding (text-embedding-ada-002, multilingual-e5)
- 🗄️ Vector databases y su funcionamiento
- 🔍 Tipos de búsqueda: vectorial, semántica, híbrida
- ⚙️ Configuración y optimización de Azure AI Search
- ✨ Mejores prácticas y patrones comunes

### 🎯 Práctica

Ejercicio práctico para implementar embeddings y búsqueda vectorial en un escenario real usando Azure AI Search.

➡️ **[Ver ejercicio práctico](./PRACTICA.md)**

**Contenido incluido:**
- 🏗️ Creación de un índice vectorial en Azure AI Search
- 📊 Generación de embeddings con Azure OpenAI
- 🔍 Implementación de búsqueda híbrida (vectorial + keyword)
- 🎯 Semantic ranking para mejorar relevancia
- 📝 Casos prácticos con datasets reales

## 🚀 Cómo usar este contenido

1. **Comienza con la teoría** - Revisa la guía teórica para familiarizarte con los conceptos de embeddings y búsqueda vectorial
2. **Practica lo aprendido** - Completa el ejercicio práctico para implementar tu propia solución de búsqueda semántica
3. **Consulta cuando lo necesites** - Usa la teoría como referencia durante la práctica y futuros proyectos

## 🔗 Recursos Adicionales

- **Notebook interactivo**: `embeddings.ipynb` - Ejemplos de código ejecutables para experimentar con embeddings
- **Parte 1**: `1) Creación del Índice con el Wizard Import Data.ipynb` - Documentación del índice, configuración semántica, vector profile y skillset.
- **Parte 2**: `2) Búsquedas en Azure AI Search.ipynb` - Ejecución de vector search, hybrid search, semantic search y semantic hybrid search.
- **Parte 3**: `3) Chatbot RAG con Azure AI Search.ipynb` - Chatbot conectado al índice RAG para consultar el dataset NTSB.

## 💡 Conceptos Clave que Aprenderás

- Cómo funcionan los embeddings y por qué son útiles
- Diferencia entre búsqueda keyword, vectorial, semántica e híbrida
- Cuándo usar cada tipo de búsqueda
- Cómo configurar Azure AI Search para búsqueda vectorial
- Técnicas de optimización y mejores prácticas

---

**📌 Nota**: Este módulo es fundamental para entender RAG (Retrieval-Augmented Generation), que se cubre en el siguiente tema.

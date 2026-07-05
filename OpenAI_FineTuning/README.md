# Fine-Tuning

Este tema cubre el fine-tuning (ajuste fino) de modelos de lenguaje en Azure AI Foundry. Aprenderás las diferentes técnicas disponibles (SFT, RFT, DPO), cómo configurar trabajos de entrenamiento, optimizar costos y evaluar resultados. A continuación encontrarás recursos teóricos y prácticos para dominar esta técnica avanzada de personalización de modelos.

## 📖 Contenido Disponible

### 📘 Teoría

Guía de referencia completa con conceptos clave, tipos de fine-tuning, configuraciones de entrenamiento, análisis de métricas y estrategias de optimización de costos.

➡️ **[Ver guía teórica](./TEORIA.md)**

**Temas cubiertos:**
- ¿Qué es el Fine-Tuning y cuándo usarlo?
- Tipos de Fine-Tuning: SFT, RFT y DPO
- Modelos compatibles y técnicas disponibles
- Proceso paso a paso (Portal y Python SDK)
- Tipos de entrenamiento: Standard, Global y Developer
- Pricing y estrategias de optimización de costos
- Mejores prácticas y consideraciones

### 🎯 Práctica

Ejercicio práctico integral para entrenar, desplegar y evaluar un modelo fine-tuned con tu propio dataset. Incluye opciones de implementación por Portal (con video) o Python SDK, más extras opcionales como Stored Completions.

➡️ **[Ver ejercicio práctico](./PRACTICA.md)**

**Entregable:**
- Jupyter Notebook con proceso completo de fine-tuning
- Dataset personalizado en formato JSONL
- Análisis de métricas (training/validation loss)
- Pruebas comparativas modelo base vs fine-tuned
- (Opcional) Implementación de Stored Completions para fine-tuning continuo

## 🚀 Cómo usar este contenido

1. **Comienza con la teoría** - Revisa la guía teórica para familiarizarte con los conceptos de fine-tuning, tipos disponibles (SFT, RFT, DPO) y configuraciones
2. **Practica lo aprendido** - Completa el ejercicio práctico entrenando tu propio modelo con un dataset personalizado
3. **Consulta cuando lo necesites** - Usa la teoría como referencia durante la práctica, especialmente las secciones de métricas y optimización de costos

## 💡 Recomendaciones

- **Antes de empezar**: Asegúrate de tener acceso a Azure AI Foundry y cuota disponible para fine-tuning
- **Elige tu modalidad**: Decide si prefieres trabajar con el Portal (más visual) o Python SDK (más automatizable)
- **Planifica tu dataset**: Dedica tiempo a crear un dataset de calidad (50-300 ejemplos bien curados)
- **Monitorea costos**: Revisa la sección de pricing en la teoría antes de entrenar modelos grandes
- **Considera los extras**: Los Stored Completions son muy útiles para fine-tuning continuo con datos de producción

---

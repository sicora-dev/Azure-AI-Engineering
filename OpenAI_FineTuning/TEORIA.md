# Fine-Tuning en Azure AI Foundry

## 📚 Índice
- [1. ¿Qué es el Fine-Tuning?](#1-qué-es-el-fine-tuning)
- [2. Casos de Uso](#2-casos-de-uso)
- [3. Beneficios del Fine-Tuning](#3-beneficios-del-fine-tuning)
- [4. Tipos de Fine-Tuning](#4-tipos-de-fine-tuning)
  - [Supervised Fine-Tuning (SFT)](#1-supervised-fine-tuning-sft-)
  - [Reinforcement Fine-Tuning (RFT)](#2-reinforcement-fine-tuning-rft-)
  - [Direct Preference Optimization (DPO)](#3-direct-preference-optimization-dpo-)
  - [Modelos que Soportan Fine-Tuning](#-modelos-que-soportan-fine-tuning)
- [5. Guía Práctica: Fine-Tuning en Azure AI Foundry](#5-guía-práctica-fine-tuning-en-azure-ai-foundry)
  - [5.1 Requisitos Previos](#51-requisitos-previos)
  - [5.2 Preparar los Datos](#52-preparar-los-datos)
  - [5.3 Proceso Paso a Paso](#53-proceso-paso-a-paso)
  - [5.4 Probar el Modelo Fine-Tuned](#54-probar-el-modelo-fine-tuned)
  - [5.5 Iteración y Mejora](#55-iteración-y-mejora)
  - [5.6 Tipos de Training Type](#56-tipos-de-training-type-)
  - [5.7 Pricing y Costos](#57-pricing-y-costos-)
- [6. Referencias](#6-referencias)

---

## 1. ¿Qué es el Fine-Tuning?

**Fine-tuning** (ajuste fino) es el proceso de tomar un modelo de lenguaje pre-entrenado y adaptarlo para realizar una tarea específica o mejorar su rendimiento en un conjunto de datos particular. Este proceso implica entrenar el modelo con un dataset más pequeño y específico mientras se ajustan ligeramente los pesos del modelo.

### Conceptos Clave

- **Modelo base**: El modelo pre-entrenado que ya tiene conocimiento general (ej: GPT-4o, GPT-4o-mini)
- **Dataset personalizado**: Conjunto de datos específico de tu dominio o tarea
- **Entrenamiento adicional**: El modelo aprende patrones específicos sin perder su conocimiento base
- **Especialización**: El modelo se vuelve experto en tu caso de uso particular

### ¿Por qué no entrenar desde cero?

Fine-tuning es mucho más eficiente que entrenar un nuevo modelo desde cero:
- **Más rápido**: Cientos o miles de ejemplos vs. millones de muestras
- **Más económico**: Menor costo computacional y tiempo de entrenamiento
- **Mejor rendimiento**: Aprovecha el conocimiento previo del modelo base

---

## 2. Casos de Uso

### Cuándo usar Fine-Tuning

El fine-tuning es ideal cuando tienes un dataset pequeño pero de alta calidad (cientos a miles de pares prompt-respuesta) y quieres mejorar el rendimiento del modelo.

### Casos de Uso Principales

#### 1. **Reducir la complejidad de prompts**
Muchos usuarios comienzan con few-shot learning, añadiendo ejemplos en el mensaje del sistema. Con el tiempo, esto genera prompts largos que aumentan el costo y la latencia. Fine-tuning permite embeber estos ejemplos en el modelo.

```
❌ Antes (Few-shot):
Prompt: 500 tokens con 10 ejemplos
Cada consulta: 500 + X tokens

✅ Después (Fine-tuned):
Prompt: 50 tokens sin ejemplos
Cada consulta: 50 + X tokens
```

#### 2. **Modificar estilo y tono**
Fine-tuning ayuda a alinear las salidas del modelo con un estilo o tono deseado:
- Chatbots de atención al cliente con tono específico
- Comunicación alineada con la marca
- Respuestas formales vs. informales

**Ejemplo**: Un chatbot de servicio al cliente de una marca de lujo debe mantener un tono formal y elegante consistente.

#### 3. **Generar outputs en formatos específicos**
Los modelos pueden ajustarse para producir salidas en formatos o esquemas específicos:
- Generación de datos estructurados
- Reportes en formatos predefinidos
- Respuestas JSON con estructura específica

**Ejemplo**: Generar siempre respuestas en formato JSON con campos específicos como `{nombre, email, consulta, prioridad}`.

#### 4. **Mejorar el uso de herramientas (Tool Calling)**
Aunque la API de Chat Completions soporta function calling, listar muchas herramientas aumenta el uso de tokens y puede generar información incorrecta. Fine-tuning con ejemplos de herramientas mejora la precisión.

**Ejemplo**: Un asistente que debe elegir entre 20 APIs diferentes puede mejorarse para seleccionar la correcta con mayor precisión.

#### 5. **Mejorar rendimiento basado en recuperación (RAG)**
Combinar fine-tuning con métodos de recuperación mejora la capacidad del modelo para:
- Integrar conocimiento externo
- Realizar tareas complejas
- Proporcionar respuestas más precisas y contextualizadas
- Filtrar información irrelevante

**Ejemplo**: Un sistema RAG que consulta documentación técnica puede ajustarse para entender mejor el contexto técnico específico.

#### 6. **Optimización para eficiencia (Distillation)**
Transferir conocimiento de un modelo grande a uno más pequeño:
- Usar datos de producción de un modelo premium (ej: GPT-4o)
- Fine-tunear un modelo más pequeño (ej: GPT-4o-mini)
- Lograr rendimiento similar con menor costo y latencia

```
Modelo Original: GPT-4o → $$$, 2s latencia
Modelo Fine-tuned: GPT-4o-mini → $, 0.5s latencia
Rendimiento: ~Similar en la tarea específica
```

---

## 3. Beneficios del Fine-Tuning

### 🎯 Mayor precisión y relevancia

- **Mejor rendimiento**: El modelo aprende patrones específicos de tu dominio
- **Respuestas más precisas**: Outputs más relevantes y de mayor calidad
- **Aprendizaje profundo**: A diferencia del few-shot learning (limitado a pocos ejemplos en el prompt), fine-tuning permite entrenar con miles de ejemplos

### ⚡ Eficiencia y ahorro de costos

- **Prompts más cortos**: No necesitas incluir múltiples ejemplos en cada consulta
- **Menos tokens**: Reducción significativa en tokens por solicitud
- **Respuestas más rápidas**: Menor tiempo de procesamiento
- **Ahorro económico**: Menos tokens = menor costo por API call

**Ejemplo de ahorro:**
```
Modelo base con few-shot:
- Prompt: 500 tokens (ejemplos) + 50 tokens (consulta) = 550 tokens
- 1000 consultas/día = 550,000 tokens/día

Modelo fine-tuned:
- Prompt: 50 tokens (consulta) = 50 tokens  
- 1000 consultas/día = 50,000 tokens/día
- Ahorro: 90% en tokens de input
```

### 📈 Escalabilidad y especialización

- **Modelos especializados**: El modelo se vuelve experto en tu dominio específico
- **Modelos más pequeños y eficientes**: Un modelo pequeño fine-tuned puede igualar o superar el rendimiento de un modelo grande general
- **Reducción de recursos**: Menores costos computacionales y mayor velocidad

---

## 4. Tipos de Fine-Tuning

Azure AI Foundry ofrece diferentes técnicas de fine-tuning según tus necesidades. Cada técnica tiene un propósito específico y se adapta a diferentes escenarios de uso.

### 1. **Supervised Fine-Tuning (SFT)** 🎯

#### ¿Qué es?

**Supervised Fine-Tuning (SFT)** es el método más directo y común de fine-tuning. Consiste en entrenar el modelo con pares de entrada-salida donde cada ejemplo tiene una respuesta "correcta" o esperada. Es como enseñarle al modelo con un libro de ejercicios resueltos: le muestras el problema y la solución correcta, y el modelo aprende a replicar ese patrón.

#### ¿Cómo funciona?

1. **Preparas datos etiquetados**: Cada ejemplo tiene un input (prompt) y un output (respuesta esperada)
2. **El modelo aprende patrones**: Durante el entrenamiento, el modelo ajusta sus pesos para minimizar la diferencia entre sus respuestas y las respuestas esperadas
3. **Optimización mediante pérdida**: Se utiliza una función de pérdida (loss function) que mide qué tan lejos está la predicción del modelo de la respuesta correcta
4. **Ajuste iterativo**: El modelo se entrena en múltiples épocas (pasadas por el dataset) hasta que converge

#### Cuándo usarlo

✅ **Ideal cuando**:
- Hay formas finitas y bien definidas de resolver un problema
- Tienes ejemplos claros de la respuesta correcta para cada situación
- Quieres enseñar al modelo una tarea particular con alta precisión
- Buscas mejorar precisión, concisión y consistencia
- Tienes un dataset de pares prompt-respuesta de alta calidad (50-500+ ejemplos)
- Necesitas que el modelo replique un formato de salida específico

❌ **No es ideal cuando**:
- Las respuestas son muy subjetivas o hay múltiples respuestas igualmente válidas
- No tienes ejemplos claros de respuestas "correctas"
- Necesitas que el modelo explore múltiples estrategias de resolución

#### Formato de datos

```json
{"messages": [
  {"role": "system", "content": "Eres un asistente experto en soporte técnico de Azure"},
  {"role": "user", "content": "Mi aplicación web no puede conectarse a la base de datos"},
  {"role": "assistant", "content": "Verificaré los pasos para diagnosticar problemas de conexión:\n1. Confirma que el firewall de Azure SQL permite tu IP\n2. Verifica que la cadena de conexión es correcta\n3. Comprueba que las credenciales son válidas\n¿Puedes compartir el mensaje de error específico que recibes?"}
]}
```

#### Ejemplos de uso práctico

**1. Chatbot de soporte técnico**
- Dataset: 300 conversaciones reales de soporte con resoluciones exitosas
- Objetivo: El modelo aprende a diagnosticar problemas y ofrecer soluciones estructuradas
- Resultado: Respuestas consistentes siguiendo el protocolo de la empresa

**2. Generación de código SQL**
- Dataset: 500 descripciones en lenguaje natural → consultas SQL correctas
- Objetivo: Traducir preguntas de negocio a SQL válido
- Resultado: Mayor precisión en la generación de consultas complejas

**3. Resumen de documentos legales**
- Dataset: 200 contratos con sus resúmenes ejecutivos
- Objetivo: Extraer información clave en formato consistente
- Resultado: Resúmenes estructurados con secciones predefinidas

### 2. **Reinforcement Fine-Tuning (RFT)** 🔄

#### ¿Qué es?

**Reinforcement Fine-Tuning (RFT)** es una técnica para mejorar modelos de razonamiento mediante un proceso basado en recompensas, en lugar de depender solo de datos etiquetados. Es útil cuando hay pocos ejemplos etiquetados o cuando se quieren comportamientos complejos de razonamiento y resolución de problemas.

#### Soporte de modelos

- `o4-mini` (`2025-04-16`) — soporte GA
- `gpt-5` (`2025-08-07`) — soporte en private preview

> El soporte de GPT-5 para RFT puede no estar disponible en todas las suscripciones.

#### ¿Cómo funciona?

1. **Datos en formato chat**: Se usan archivos JSONL con `messages`
2. **Último mensaje de usuario**: La última entrada del ejemplo debe tener rol `user`
3. **Campos extra**: Se pueden incluir campos adicionales para que los use el grader
4. **Grader**: Se define una función de evaluación que calcula la recompensa
5. **Entrenamiento y validación**: Deben existir datasets de entrenamiento y validación
6. **Iteración guiada por recompensa**: El modelo ajusta su comportamiento según las puntuaciones obtenidas

#### Conceptos clave

- **Recompensa**: Puntuación numérica que guía el aprendizaje
- **Graders**: Pueden ser de comparación de texto, modelo, código Python o multigrader
- **Namespaces**: Los graders pueden usar `sample` para la salida del modelo y `item` para los campos del dataset
- **Reasoning tokens**: RFT también mide cuántos tokens de razonamiento produce el modelo durante el entrenamiento

#### Cuándo usarlo

✅ **Ideal cuando**:
- Quieres mejorar modelos de razonamiento
- Hay comportamientos complejos difíciles de capturar solo con etiquetas
- Puedes definir una señal de recompensa útil
- Necesitas evaluar tanto el resultado como la calidad del razonamiento

❌ **No es ideal cuando**:
- No puedes definir un grader fiable
- Solo necesitas imitar respuestas conocidas
- No dispones de datos de entrenamiento y validación

#### Formato de datos

```json
{
  "messages": [
    {
      "role": "developer",
      "content": "Tu tarea es resolver acertijos lógicos."
    },
    {
      "role": "user",
      "content": "1 ? 2 ? 3 ? 4 ? 5 ? 6 ? 7 ? 8 ? 9 = 100"
    }
  ],
  "solution": "1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 * 9 = 100"
}
```

#### Graders

- **Text comparison**: compara la salida con una referencia
- **Model**: usa otro modelo para puntuar
- **Python / custom code**: calcula la puntuación con código determinista
- **Multigrader**: combina varias señales de evaluación

#### Hiperparámetros

- `eval_interval`: cada cuántos pasos se ejecuta evaluación
- `eval_samples`: cuántas muestras se usan en evaluación
- `compute_multiplier`: multiplica el cómputo usado para explorar durante el entrenamiento
- `reasoning_effort`: nivel de esfuerzo de razonamiento (`low`, `medium`, `high`)

#### Interpretación de resultados

- `train_reward_mean` y `valid_reward_mean` deberían tender a subir
- `train_reasoning_tokens_mean` y `valid_reasoning_tokens_mean` muestran cómo cambia el coste de razonamiento
- El sistema crea evaluaciones automáticas periódicas usando el dataset de validación

#### Proyectos y datasets de ejemplo

- **Countdown Demo**: razonamiento matemático con RFT
- **MedMCQ**: preguntas de opción múltiple del dominio médico
- **ClauseMatching**: resumido e interpretación de cláusulas legales

#### Ejemplos de uso práctico

**1. Resolución de acertijos lógicos**
- Escenario: Encontrar la combinación correcta de operaciones
- Proceso: El modelo explora varias soluciones
- Resultado: Mejor capacidad de razonamiento estructurado

**2. Matemáticas complejas**
- Escenario: Problemas con varias estrategias válidas
- Proceso: El grader puntúa pasos y solución final
- Resultado: Más precisión en tareas de razonamiento

**3. Dominio médico o legal**
- Escenario: Selección de hipótesis o interpretación de cláusulas
- Proceso: Se evalúa la calidad de la respuesta y del razonamiento
- Resultado: Respuestas más útiles y consistentes

### 3. **Direct Preference Optimization (DPO)** ⚖️

#### ¿Qué es?

**Direct Preference Optimization (DPO)** es una técnica de alineación que ajusta el modelo basándose en preferencias humanas comparativas. En lugar de decir "esta es LA respuesta correcta" (SFT) o dar puntuaciones numéricas (RFT), simplemente le muestras al modelo dos respuestas y le indicas cuál es mejor. Es más eficiente computacionalmente que RLHF (Reinforcement Learning from Human Feedback) y logra resultados similares.

#### ¿Cómo funciona?

1. **Pares de preferencia**: Para cada prompt, generas dos respuestas: una preferida y una rechazada
2. **Aprendizaje comparativo**: El modelo aprende a asignar mayor probabilidad a respuestas preferidas
3. **Sin modelo de recompensa externo**: A diferencia de RLHF, DPO optimiza directamente las preferencias sin necesitar un modelo de recompensa separado
4. **Ajuste de distribución**: El modelo ajusta su distribución de probabilidad para favorecer el estilo/contenido preferido
5. **Estabilidad**: Más estable y rápido de entrenar que RLHF tradicional

#### ¿Por qué es diferente de SFT y RFT?

- **vs SFT**: No necesita respuestas "perfectas", solo comparaciones relativas (A es mejor que B)
- **vs RFT**: No necesita puntuaciones numéricas ni múltiples iteraciones de exploración
- **vs RLHF**: Más eficiente, sin necesidad de entrenar un modelo de recompensa separado

#### Cuándo usarlo

✅ **Ideal cuando**:
- Quieres alinear respuestas con preferencias o valores específicos
- Es más fácil comparar dos respuestas que dar una puntuación absoluta
- Buscas ajustar el "estilo" o "tono" de las respuestas
- Tienes ejemplos de respuestas preferidas vs no preferidas (pueden ser generadas por el propio modelo)
- Necesitas un método más eficiente que RLHF tradicional
- Quieres reducir comportamientos indeseados específicos

❌ **No es ideal cuando**:
- Necesitas enseñar conocimiento nuevo (usa SFT primero)
- No puedes generar o obtener pares de respuestas comparables
- Las preferencias son muy inconsistentes o contradictorias

#### Formato de datos

```json
{
  "messages": [
    {"role": "system", "content": "Eres un asistente profesional de una marca de lujo"},
    {"role": "user", "content": "¿Pueden enviar mi pedido más rápido?"}
  ],
  "preferred_output": "Entiendo la importancia de recibir su pedido con prontitud. Permítame verificar las opciones de envío exprés disponibles para usted. ¿Cuál es su número de pedido?",
  "non_preferred_output": "Claro! Dale a envío express al hacer el checkout y listo, te llega rapidito. 😊"
}
```

#### Ejemplos de uso práctico

**1. Alineación de tono de marca**
- Escenario: Asistente de marca de lujo debe mantener tono elegante
- Datos: Respuestas formales (preferidas) vs informales (rechazadas)
- Resultado: Consistencia de marca en todas las interacciones

**2. Reducción de verbosidad**
- Escenario: Respuestas demasiado largas que cansan al usuario
- Datos: Respuestas concisas (preferidas) vs extensas (rechazadas)
- Resultado: Modelo aprende a ser más directo

**3. Mejora de seguridad**
- Escenario: Evitar respuestas que puedan malinterpretarse
- Datos: Respuestas seguras (preferidas) vs arriesgadas (rechazadas)
- Resultado: Mayor alineación con políticas de seguridad

**4. Estilo de comunicación técnica**
- Escenario: Balance entre tecnicismos y claridad
- Datos: Explicaciones claras (preferidas) vs jerga excesiva (rechazadas)
- Resultado: Comunicación técnica más accesible

**5. Ajuste cultural**
- Escenario: Adaptar respuestas a contexto cultural específico
- Datos: Respuestas culturalmente apropiadas (preferidas) vs inapropiadas (rechazadas)
- Resultado: Mayor sensibilidad cultural

### 📊 Comparación Visual de Técnicas

| Característica | SFT | RFT | DPO |
|----------------|-----|-----|-----|
| **Tipo de datos** | Respuestas correctas | Recompensas numéricas | Pares de preferencia |
| **Objetivo principal** | Imitar ejemplos | Mejorar razonamiento | Alinear preferencias |
| **Complejidad** | Baja | Alta | Media |
| **Costo computacional** | Bajo | Alto | Medio |
| **Tiempo de entrenamiento** | Rápido | Lento | Moderado |
| **Requiere exploración** | No | Sí | No |
| **Mejor para** | Tareas específicas | Problemas complejos | Ajuste de estilo |
| **Cantidad de datos típica** | 50-1000+ ejemplos | Miles de interacciones | 100-1000+ pares |

### 🎯 Modelos que Soportan Fine-Tuning

Azure AI Foundry permite hacer fine-tuning en diversos modelos, cada uno con diferentes capacidades y técnicas disponibles:

![Modelos disponibles para fine-tuning en Azure](../../images/fine-tuning-models.jpeg)

[Referencia](https://learn.microsoft.com/en-us/azure/foundry/foundry-models/concepts/models-sold-directly-by-azure?pivots=azure-openai&tabs=global-standard-aoai%2Cglobal-standard#fine-tuning-models)

### Combinación de Técnicas

Puedes **apilar técnicas** para mejores resultados:

1. **Paso 1 - SFT**: Crear un modelo base personalizado optimizado para tu caso de uso
2. **Paso 2 - DPO**: Alinear las respuestas con preferencias específicas

```
Modelo Base → [SFT] → Modelo Especializado → [DPO] → Modelo Alineado
```

---

## 5. Guía Práctica: Fine-Tuning en Azure AI Foundry

### 5.1 Requisitos Previos

#### Requisitos de Azure

- ✅ Suscripción de Azure activa
- ✅ Acceso a Azure AI Foundry (anteriormente Azure AI Studio)
- ✅ Proyecto creado en Azure AI Foundry
- ✅ Permisos para crear y desplegar modelos
- ✅ Cuota disponible para el modelo que deseas fine-tunear

#### Requisitos de Software

Para trabajar con Python:
```bash
pip install openai
# o con Azure AI SDK
pip install azure-ai-projects azure-identity
```

### 5.2 Preparar los Datos

#### Formato de Datos: JSONL

Los datos de entrenamiento y validación **deben** estar en formato **JSON Lines (JSONL)**, con formato conversacional compatible con la API de Chat Completions.

#### Estructura de un archivo JSONL

Cada línea es un objeto JSON independiente:

```jsonl
{"messages": [{"role": "system", "content": "Eres un experto en..."}, {"role": "user", "content": "¿Qué es...?"}, {"role": "assistant", "content": "Es..."}]}
{"messages": [{"role": "system", "content": "Eres un experto en..."}, {"role": "user", "content": "¿Cómo se...?"}, {"role": "assistant", "content": "Se hace..."}]}
```

#### Ejemplo Completo: training_set.jsonl

```jsonl
{"messages": [{"role": "system", "content": "Eres un asistente de soporte técnico especializado en Azure."}, {"role": "user", "content": "¿Cómo creo un recurso de Azure OpenAI?"}, {"role": "assistant", "content": "Para crear un recurso de Azure OpenAI:\n1. Accede al portal de Azure\n2. Busca 'Azure OpenAI'\n3. Haz clic en 'Crear'\n4. Completa el formulario con nombre, región y pricing tier\n5. Revisa y crea el recurso"}]}
{"messages": [{"role": "system", "content": "Eres un asistente de soporte técnico especializado en Azure."}, {"role": "user", "content": "¿Qué es un deployment en Azure OpenAI?"}, {"role": "assistant", "content": "Un deployment en Azure OpenAI es una instancia de un modelo específico que puedes usar para hacer inferencias. Necesitas crear un deployment para poder llamar al modelo a través de la API."}]}
{"messages": [{"role": "system", "content": "Eres un asistente de soporte técnico especializado en Azure."}, {"role": "user", "content": "¿Cómo obtengo las API keys?"}, {"role": "assistant", "content": "Para obtener las API keys:\n1. Ve a tu recurso de Azure OpenAI en el portal\n2. En el menú lateral, selecciona 'Keys and Endpoint'\n3. Copia la KEY 1 o KEY 2\n4. También encontrarás el endpoint necesario para las llamadas API"}]}
```

#### Ejemplo: validation_set.jsonl

```jsonl
{"messages": [{"role": "system", "content": "Eres un asistente de soporte técnico especializado en Azure."}, {"role": "user", "content": "¿Puedo cambiar la región de mi recurso?"}, {"role": "assistant", "content": "No puedes cambiar la región de un recurso existente. Si necesitas cambiar de región, debes crear un nuevo recurso en la región deseada y eliminar el antiguo."}]}
{"messages": [{"role": "system", "content": "Eres un asistente de soporte técnico especializado en Azure."}, {"role": "user", "content": "¿Cuál es la diferencia entre GPT-4 y GPT-4o?"}, {"role": "assistant", "content": "GPT-4o es una versión optimizada de GPT-4 que ofrece mejor rendimiento, menor latencia y mejor relación calidad-precio. Además, GPT-4o tiene capacidades multimodales mejoradas (visión y texto)."}]}
```

#### Recomendaciones de Datos

| Aspecto | Recomendación |
|---------|---------------|
| **Cantidad mínima** | 50 ejemplos (mejor 100+) |
| **Cantidad recomendada** | 500-1000 ejemplos para mejores resultados |
| **Split Train/Validation** | 80% entrenamiento / 20% validación |
| **Calidad** | Mejor calidad > cantidad |
| **Diversidad** | Cubrir diferentes escenarios y casos edge |
| **Consistencia** | Formato consistente en todos los ejemplos |
| **System message** | Es recomendable que se mantenga en todos los ejemplos |

### 5.3 Proceso Paso a Paso

#### Opción 1: Usar Azure AI Foundry Studio (Interfaz Web)

##### Paso 1: Acceder a tu Proyecto

1. Ve a [Azure AI Foundry](https://ai.azure.com/)
2. Inicia sesión con tu cuenta de Azure
3. Selecciona tu proyecto existente o crea uno nuevo

##### Paso 2: Preparar Archivos JSONL

Antes de comenzar, asegúrate de tener preparados:
- `training_set.jsonl` - Conjunto de entrenamiento
- `validation_set.jsonl` - Conjunto de validación (opcional pero recomendado)

##### Paso 3: Iniciar Fine-Tuning

1. En el menú, ve a **Build** > **Fine-tune**
2. Haz clic en **+ Fine-tune**

###### 3.1: Configuraciones iniciales

1. Selecciona el modelo base que deseas fine-tunear (ej: gpt-4o-mini-2024-07-18)
2. Selecciona el método (SFT, RFT, DPO)
3. Selecciona el training type según disponibilidad (Standard, Global, Developer)

###### 3.2: Cargar datos

1. **Training data**: 
   - Haz clic en **Upload file**
   - Selecciona tu archivo `training_set.jsonl`
   - Espera a que se valide el formato

2. **Validation data** (opcional):
   - Haz clic en **Upload file**
   - Selecciona tu archivo `validation_set.jsonl`

3. **Suffix**: Añade un sufijo al nombre del modelo (ej: "soporte-azure-v1")

###### 3.3: Configurar hiperparámetros (opcional)

Puedes usar la configuración por defecto o ajustar:

- **Number of epochs**: Número de pasadas por el dataset (default: auto)
- **Batch size**: Tamaño del lote (default: auto)
- **Learning rate multiplier**: Multiplicador de tasa de aprendizaje (default: auto)
- **Seed**: Para reproducibilidad (opcional)
- **DPO - beta**: Controla cuánto puede alejarse el modelo del original al aprender preferencias; alto = más conservador, bajo = más cambio.
- **RFT - eval_interval**: Cada cuántos pasos el entrenamiento hace una pausa para evaluar cómo va.
- **RFT - eval_samples**: Cuántos ejemplos toma para hacer esa evaluación.
- **RFT - compute_multiplier**: Cuánto cómputo extra usa para probar y explorar soluciones durante el entrenamiento.
- **RFT - reasoning_effort**: Esfuerzo de razonamiento del modelo durante el entrenamiento (`low`, `medium`, `high`).

> 💡 **Tip**: Para comenzar, usa los valores automáticos. Ajusta solo si tienes experiencia o necesitas experimentar.

Haz clic en **Submit** para iniciar el fine-tuning

##### Paso 4: Monitorear el Entrenamiento

1. Verás el job en la sección **Fine-tuning**
2. El estado puede ser:
   - `queued` - En cola
   - `running` - Entrenando
   - `succeeded` - Completado exitosamente
   - `failed` - Falló

3. El tiempo de entrenamiento depende del tamaño del dataset (minutos a horas)

4. Una vez completado, verás métricas como:
   - **Training loss**: Pérdida en entrenamiento
   - **Validation loss**: Pérdida en validación
   - **Training tokens**: Tokens procesados

##### Paso 5: Desplegar el Modelo

1. Una vez el job tenga estado `succeeded`
2. Haz clic en el modelo fine-tuned
3. Clic en **Deploy**
4. Configura:
   - **Deployment name**: Nombre del despliegue
   - **Tokens per minute rate limit**: Límite de tokens por minuto

5. Haz clic en **Deploy**

#### Opción 2: Usar Python SDK

Ver la documentación en [este enlace](https://learn.microsoft.com/es-es/azure/foundry/openai/how-to/fine-tuning?tabs=oai-sdk&pivots=programming-language-python)

### 5.4 Probar el Modelo Fine-Tuned

#### Desde Azure AI Foundry Studio

1. Ve a **Build** > **Deployments**
2. Encuentra tu deployment fine-tuned
3. Haz clic en **Open in playground**
4. Prueba con diferentes consultas
5. Compara con el modelo base

#### Con Python

```python
# Configurar el cliente para usar el modelo fine-tuned
client = AzureOpenAI(
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version="2025-04-01-preview",
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT")
)

# Hacer una consulta al modelo fine-tuned
response = client.chat.completions.create(
    model="tu-deployment-name",  # Nombre de tu deployment
    messages=[
        {"role": "system", "content": "Eres un asistente de soporte técnico especializado en Azure."},
        {"role": "user", "content": "¿Cómo creo un recurso de Azure OpenAI?"}
    ],
)

print(response.choices[0].message.content)
```

#### Comparación con Modelo Base

```python
def compare_models(user_query, system_message):
    """Compara respuestas entre modelo base y fine-tuned"""
    
    # Modelo base
    base_response = client.chat.completions.create(
        model="gpt-4o-mini",  # Deployment del modelo base
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_query}
        ],
        max_tokens=500,
        temperature=0.7
    )
    
    # Modelo fine-tuned
    finetuned_response = client.chat.completions.create(
        model="tu-deployment-finetuned",  # Tu modelo fine-tuned
        messages=[
            {"role": "system", "content": system_message},
            {"role": "user", "content": user_query}
        ],
        max_tokens=500,
        temperature=0.7
    )
    
    print("=" * 60)
    print("MODELO BASE:")
    print(base_response.choices[0].message.content)
    print("\n" + "=" * 60)
    print("MODELO FINE-TUNED:")
    print(finetuned_response.choices[0].message.content)
    print("=" * 60)

# Probar
system_msg = "Eres un asistente de soporte técnico especializado en Azure."
query = "¿Cómo obtengo las API keys de Azure OpenAI?"
compare_models(query, system_msg)
```

### 5.5 Iteración y Mejora

#### Evaluación del Modelo

1. **Prueba con casos reales**: Usa casos de tu aplicación real
2. **Compara métricas**:

    - **train_loss**: Error del modelo en el lote de entrenamiento; debe bajar con el tiempo.
    - **full_valid_loss**: Error del modelo en validación; debe bajar al final de cada epoch.
    - **train_mean_token_accuracy**: Porcentaje de tokens predichos correctamente en entrenamiento; debe subir.
    - **full_valid_mean_token_accuracy**: Porcentaje de tokens predichos correctamente en validación; debe subir.
    
    🚨 Overfitting:
    Training Loss: 0.1 (muy bajo)
    Validation Loss: 2.5 (muy alto)
    → El modelo memorizó en lugar de aprender
    → Solución: Más datos, menos epochs, más diversidad

    🚨 Underfitting:
    Training Loss: 2.0 (alto)
    Validation Loss: 2.1 (alto)
    → El modelo no está aprendiendo bien
    → Solución: Más epochs, mejor calidad de datos, revisar formato
        
3. **Feedback de usuarios**: Recopila retroalimentación real

#### Mejora Continua

Si el modelo no cumple expectativas:

1. **Revisa tus datos**:
   - ¿Son de alta calidad?
   - ¿Son suficientemente diversos?
   - ¿Cubren todos los casos edge?

2. **Añade más ejemplos**:
   - Especialmente de casos donde falla
   - Mantén balance en tipos de consultas

3. **Ajusta hiperparámetros**:
   - Prueba con diferentes números de epochs
   - Ajusta learning rate si tienes experiencia

4. **Haz fine-tuning continuo**:
   - Puedes hacer fine-tuning sobre un modelo ya fine-tuned
   - Usa datos de producción para mejorar iterativamente

```python
# Fine-tuning continuo (sobre modelo ya fine-tuned)
response = client.fine_tuning.jobs.create(
    training_file=new_training_file_id,
    validation_file=new_validation_file_id,
    model="gpt-4o-mini.ft-abc123",  # Tu modelo fine-tuned previo
    suffix="v2"
)
```

### 5.6 Tipos de Training Type 🔧

Cuando configuras un trabajo de fine-tuning en Azure AI Foundry, eliges el **training type** según residencia de datos, coste y tolerancia a interrupciones.

| Tipo | Resumen | Cuándo usarlo |
|---|---|---|
| **Standard** ⭐ | Ejecuta el entrenamiento en la región del recurso con residencia de datos garantizada. | Producción regulada o datos sensibles. |
| **Global** 🌍 | Usa capacidad fuera de la región para abaratar y acelerar el inicio. | Cuando no hay restricciones de residencia de datos. |
| **Developer** 💰 | Usa capacidad inactiva con el menor coste, pero sin SLA ni estabilidad. | Pruebas, prototipos y aprendizaje. |

**Regla rápida:** Standard para compliance, Global para equilibrio coste/velocidad, Developer para experimentar barato.

### 5.7 Pricing y Costos 💰

El fine-tuning en Azure tiene diferentes componentes de costo que debes considerar al planificar tu implementación. Los costos se dividen en tres fases principales: entrenamiento, hosting del modelo, y uso (inferencia).

#### 🔍 Dónde Consultar el Pricing

Azure ofrece información detallada de precios según el tipo de modelo:

##### 1. **Modelos de Azure OpenAI (GPT-4o, GPT-4o-mini, GPT-4, GPT-3.5)**

🔗 **[Azure OpenAI Pricing - Fine-tuning Models](https://azure.microsoft.com/en-us/pricing/details/azure-openai/)**


**Navega a la sección:** "Fine-tuning models" dentro de la página de pricing de Azure OpenAI.

##### 2. **Otros Modelos (Llama, Mistral, Phi, etc.) - Model Catalog**

🔗 **[Azure AI Foundry - Fine-tuning Models Pricing](https://azure.microsoft.com/en-us/pricing/details/ai-foundry-models/fine-tuning-models/)**


#### 💵 Componentes del Costo

- Costo por token de **entrenamiento** (training tokens)
- Costo por token de **entrada** (input tokens) para modelos fine-tuned
- Costo por token de **salida** (output tokens) para modelos fine-tuned
- Costo de **hosting** del modelo (por hora)
- Costo por token de **grader** tanto input como output (solo para RFT)
- Variaciones de precio por tipo de entrenamiento

[Ejemplo](https://learn.microsoft.com/en-us/azure/foundry/openai/how-to/fine-tuning-cost-management)

#### 🎯 Estrategias de Optimización de Costos

**1. Dataset**
- Calidad > Cantidad: 500 ejemplos buenos mejor que 5000 mediocres
- Limpia y filtra: Solo datos de alta calidad
- Valida antes: Prueba con subset pequeño primero

**2. Deployments**
- Elimina modelos no usados (costo 24/7 aunque no se usen)
- Revisa mensualmente: Borra deployments inactivos
- Consolida: Un modelo para múltiples casos similares

**3. Training Type**
- Developer: Experimentación y aprendizaje (máximo ahorro)
- Global: Producción sin restricciones de datos (ahorro ~20-30%)
- Standard: Solo si necesitas residencia de datos

**4. Distillation**
- Recopila outputs de GPT-4o en producción
- Fine-tunea GPT-4o-mini con esos datos
- Migra tráfico → Ahorro ~70% con calidad similar

**5. Monitoreo**
- Trackea costos por deployment
- Revisa métricas de uso semanalmente
- Ajusta epochs/batch size según resultados

> 💡 **Recomendación Final**: Comienza con un modelo pequeño (GPT-4o-mini), un dataset curado de 100-500 ejemplos, y valida el ROI antes de escalar. El fine-tuning debe reducir costos operacionales o mejorar significativamente la calidad para justificar la inversión.

---

## 6. Referencias

### Documentación Oficial de Microsoft

1. **Conceptos de Fine-Tuning**
   - [Azure OpenAI Fine-Tuning Considerations](https://learn.microsoft.com/azure/ai-foundry/openai/concepts/fine-tuning-considerations)
   - Explica conceptos teóricos, beneficios, tipos y limitaciones

2. **Guías Prácticas**
   - [Customize a model with fine-tuning (Studio)](https://learn.microsoft.com/azure/ai-foundry/how-to/fine-tune)
   - [Customize a model with fine-tuning (Python)](https://learn.microsoft.com/azure/ai-foundry/openai/how-to/fine-tuning?pivots=programming-language-python)
   - [Customize a model with fine-tuning (REST API)](https://learn.microsoft.com/azure/ai-foundry/openai/how-to/fine-tuning?pivots=rest-api)

3. **Modelos y Disponibilidad**
   - [Azure OpenAI Service models](https://learn.microsoft.com/azure/ai-services/openai/concepts/models)
   - Lista de modelos disponibles para fine-tuning por región

4. **SDK y APIs**
   - [Azure OpenAI Python SDK](https://github.com/openai/openai-python)
   - [Azure AI Projects SDK](https://learn.microsoft.com/python/api/overview/azure/ai-projects-readme)

5. **Mejores Prácticas**
   - [Prompt engineering techniques](https://learn.microsoft.com/azure/ai-foundry/openai/concepts/prompt-engineering)
   - [System message framework](https://learn.microsoft.com/azure/ai-services/openai/concepts/system-message)

### Recursos Adicionales

- **Azure AI Foundry Portal**: [https://ai.azure.com/](https://ai.azure.com/)
- **Azure Portal**: [https://portal.azure.com/](https://portal.azure.com/)
- **Pricing Calculator**: [https://azure.microsoft.com/pricing/calculator/](https://azure.microsoft.com/pricing/calculator/)

### Comunidad y Soporte

- **Microsoft Learn**: [https://learn.microsoft.com/](https://learn.microsoft.com/)
- **Azure OpenAI Forum**: [Microsoft Q&A](https://learn.microsoft.com/answers/)
- **GitHub Issues**: [OpenAI Python SDK](https://github.com/openai/openai-python/issues)

---

## 📌 Resumen Ejecutivo

### ¿Qué es Fine-Tuning?
Proceso de adaptar un modelo pre-entrenado a tu caso de uso específico mediante entrenamiento adicional con datos propios.

### ¿Cuándo usarlo?
- Tienes 100+ ejemplos de alta calidad
- Necesitas reducir costos de tokens (prompts largos)
- Quieres formato/estilo específico y consistente
- Few-shot learning no es suficiente

### Beneficios Clave
1. **Mayor precisión** en tu dominio específico
2. **Menores costos** (prompts más cortos)
3. **Mejor rendimiento** (respuestas más rápidas)
4. **Consistencia** en outputs

### Proceso Resumido
```
1. Preparar datos → training_set.jsonl + validation_set.jsonl
2. Subir archivos → Azure AI Foundry o Python SDK
3. Crear job → Seleccionar modelo base y configurar
4. Monitorear → Esperar entrenamiento (minutos a horas)
5. Evaluar → Revisar métricas y probar modelo
6. Desplegar → Crear deployment y usar en producción
7. Mejorar → Iterar basado en feedback real
```

### Costos Típicos
- Training: Por tokens procesados
- Hosting: Por hora de deployment
- Inferencia: Similar o mayor al modelo base
- **Pero**: Ahorro en tokens puede compensar

### Tips Finales
✓ Calidad de datos > Cantidad  
✓ Empieza con defaults  
✓ Evalúa rigurosamente antes de producción  
✓ Monitorea y mejora continuamente  
✓ Documenta todo

---


Para cualquier duda, consulta la [documentación oficial de Microsoft](https://learn.microsoft.com/azure/ai-foundry/openai/how-to/fine-tuning) o experimenta directamente en [Azure AI Foundry](https://ai.azure.com/).

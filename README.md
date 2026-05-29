# 📊 LLM Benchmark Dashboard

Herramienta para evaluar y comparar el rendimiento de múltiples modelos de IA 
(Gemini, GPT-4o, Claude) en tareas personalizadas.

## 🚀 Características

- Comparación simultánea de múltiples LLMs
- Métricas por modelo: latencia, tokens y costo estimado
- Evaluación automática con LLM-as-Judge
- Dashboard interactivo con Streamlit
- Categorías de prueba: general, matemáticas, código, creatividad

## 🛠️ Tech Stack

- Python 3.12+
- Streamlit
- Google Gemini 2.0 Flash
- OpenAI GPT-4o
- Anthropic Claude Sonnet
- Plotly

## ⚙️ Instalación

1. Clona el repositorio
```bash
git clone https://github.com/tu-usuario/llm-evaluator.git
cd llm-evaluator
```

2. Instala las dependencias
```bash
pip install -r requirements.txt
```

3. Configura tus API keys
```bash
cp .env.example .env
# Edita .env con tus keys
```

4. Ejecuta el dashboard
```bash
streamlit run dashboard/app.py
```

## 🔑 Variables de entorno

Crea un archivo `.env` basado en `.env.example`:

```env
OPENAI_API_KEY=
ANTHROPIC_API_KEY=
GOOGLE_API_KEY=
```

## 📁 Estructura del proyecto
## 📸 Demo

> Agrega aquí capturas de pantalla del dashboard funcionando

## 📄 Licencia

MIT
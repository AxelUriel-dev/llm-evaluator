import streamlit as st
import plotly.graph_objects as go
import os
import sys
import time
import json
from dotenv import load_dotenv

load_dotenv()
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from google import genai
from google.genai import types

st.set_page_config(page_title="LLM Benchmark Dashboard", layout="wide")
st.title("📊 LLM Benchmark Dashboard")

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Configuración")
    api_key = os.getenv("GOOGLE_API_KEY")
    if api_key:
        st.success("✅ Gemini conectado")
    else:
        st.error("❌ Gemini no configurado")

# --- Función directa sin async ---
def call_gemini(prompt: str, system: str = "") -> dict:
    client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    start = time.monotonic()
    try:
        config = types.GenerateContentConfig(
            system_instruction=system if system else None,
        )
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
            config=config,
        )
        latency = (time.monotonic() - start) * 1000
        return {
            "content": response.text,
            "input_tokens": response.usage_metadata.prompt_token_count,
            "output_tokens": response.usage_metadata.candidates_token_count,
            "latency_ms": latency,
            "error": None,
        }
    except Exception as e:
        return {"content": "", "input_tokens": 0, "output_tokens": 0,
                "latency_ms": 0, "error": str(e)}

def evaluate_with_gemini(prompt: str, response: str, expected: str) -> dict:
    judge_prompt = f"""
Evalúa la siguiente respuesta de un modelo de IA.
Pregunta: {prompt}
Respuesta esperada: {expected or 'N/A'}
Respuesta del modelo: {response}

Devuelve ÚNICAMENTE un JSON sin texto adicional:
{{"score": 0-10, "accuracy": 0-10, "clarity": 0-10, "completeness": 0-10, "reasoning": "explicación"}}
"""
    result = call_gemini(judge_prompt)
    try:
        clean = result["content"].strip()
        if "```" in clean:
            clean = clean.split("```")[1]
            if clean.startswith("json"):
                clean = clean[4:]
        return json.loads(clean)
    except:
        return {"score": 0, "accuracy": 0, "clarity": 0,
                "completeness": 0, "reasoning": "Error al evaluar"}

# --- Input ---
st.subheader("🧪 Crear prueba")
prompt = st.text_area("Escribe tu pregunta:", placeholder="¿Cuál es la capital de Francia?")
expected = st.text_input("Respuesta esperada (opcional):", placeholder="París")
category = st.selectbox("Categoría:", ["general", "matemáticas", "código", "creatividad"])
run_btn = st.button("▶ Ejecutar benchmark", type="primary")

# --- Resultados ---
if run_btn and prompt:
    if not os.getenv("GOOGLE_API_KEY"):
        st.error("Agrega tu GOOGLE_API_KEY en el archivo .env")
    else:
        with st.spinner("Consultando Gemini..."):
            result = call_gemini(prompt)

        if result["error"]:
            st.error(f"Error: {result['error']}")
        else:
            st.subheader("📋 Resultados")
            with st.expander("🤖 gemini-2.0-flash", expanded=True):
                col1, col2, col3 = st.columns(3)
                col1.metric("⏱ Latencia", f"{result['latency_ms']:.0f} ms")
                col2.metric("🔢 Tokens", result['input_tokens'] + result['output_tokens'])
                col3.metric("💰 Costo", f"${(result['input_tokens'] * 0.10 + result['output_tokens'] * 0.40) / 1_000_000:.6f}")
                st.markdown("**Respuesta:**")
                st.write(result["content"])

                if expected:
                    with st.spinner("Evaluando respuesta..."):
                        score = evaluate_with_gemini(prompt, result["content"], expected)
                    st.markdown("**📊 Evaluación:**")
                    cols = st.columns(4)
                    cols[0].metric("Score", f"{score.get('score', 0)}/10")
                    cols[1].metric("Precisión", f"{score.get('accuracy', 0)}/10")
                    cols[2].metric("Claridad", f"{score.get('clarity', 0)}/10")
                    cols[3].metric("Completitud", f"{score.get('completeness', 0)}/10")
                    st.info(f"💬 {score.get('reasoning', '')}")
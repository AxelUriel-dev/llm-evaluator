import streamlit as st
import os
import sys
import time
import json
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
from dotenv import load_dotenv

load_dotenv()
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.database import init_db, save_result, get_history, get_stats_by_model, get_all_results_for_export
from src.dataset_loader import load_dataset, get_available_datasets
init_db()

from openai import OpenAI

st.set_page_config(page_title="LLM Benchmark Dashboard", layout="wide")
st.title("📊 LLM Benchmark Dashboard")

# --- Sidebar ---
with st.sidebar:
    st.header("⚙️ Configuración")
    if os.getenv("GOOGLE_API_KEY"):
        st.success("✅ Gemini conectado")
    else:
        st.warning("⚠️ Gemini no configurado")
    if os.getenv("OPENAI_API_KEY"):
        st.success("✅ OpenAI conectado")
    else:
        st.warning("⚠️ OpenAI no configurado")

# --- Funciones de llamada ---
def call_openai(prompt: str, system: str = "") -> dict:
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    start = time.monotonic()
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system or "You are a helpful assistant."},
                {"role": "user", "content": prompt},
            ],
        )
        latency = (time.monotonic() - start) * 1000
        input_tokens = resp.usage.prompt_tokens
        output_tokens = resp.usage.completion_tokens
        return {
            "content": resp.choices[0].message.content,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": latency,
            "cost_usd": (input_tokens * 0.15 + output_tokens * 0.60) / 1_000_000,
            "error": None,
        }
    except Exception as e:
        return {"content": "", "input_tokens": 0, "output_tokens": 0,
                "latency_ms": 0, "cost_usd": 0, "error": str(e)}

def call_gemini(prompt: str, system: str = "") -> dict:
    from google import genai
    from google.genai import types
    client = genai.Client(api_key=os.getenv("GOOGLE_API_KEY"))
    start = time.monotonic()
    try:
        response = client.models.generate_content(
            model="gemini-2.0-flash",
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=system if system else None,
            )
        )
        latency = (time.monotonic() - start) * 1000
        input_tokens = response.usage_metadata.prompt_token_count
        output_tokens = response.usage_metadata.candidates_token_count
        return {
            "content": response.text,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "latency_ms": latency,
            "cost_usd": (input_tokens * 0.10 + output_tokens * 0.40) / 1_000_000,
            "error": None,
        }
    except Exception as e:
        return {"content": "", "input_tokens": 0, "output_tokens": 0,
                "latency_ms": 0, "cost_usd": 0, "error": str(e)}

def evaluate_response(judge_fn, prompt: str, response: str, expected: str) -> dict:
    judge_prompt = f"""
Evalúa la siguiente respuesta de un modelo de IA.
Pregunta: {prompt}
Respuesta esperada: {expected or 'N/A'}
Respuesta del modelo: {response}

Devuelve ÚNICAMENTE un JSON sin texto adicional:
{{"score": 0-10, "accuracy": 0-10, "clarity": 0-10, "completeness": 0-10, "reasoning": "explicación breve"}}
"""
    result = judge_fn(judge_prompt)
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

def render_model_result(model_name: str, result: dict, judge_fn, prompt: str, expected: str, category: str):
    with st.expander(f"🤖 {model_name}", expanded=True):
        if result["error"]:
            st.error(f"Error: {result['error']}")
            return
        col1, col2, col3 = st.columns(3)
        col1.metric("⏱ Latencia", f"{result['latency_ms']:.0f} ms")
        col2.metric("🔢 Tokens", result['input_tokens'] + result['output_tokens'])
        col3.metric("💰 Costo", f"${result['cost_usd']:.6f}")
        st.markdown("**Respuesta:**")
        st.write(result["content"])

        evaluation = None
        if expected:
            with st.spinner("Evaluando..."):
                evaluation = evaluate_response(judge_fn, prompt, result["content"], expected)
            st.markdown("**📊 Evaluación:**")
            cols = st.columns(4)
            cols[0].metric("Score", f"{evaluation.get('score', 0)}/10")
            cols[1].metric("Precisión", f"{evaluation.get('accuracy', 0)}/10")
            cols[2].metric("Claridad", f"{evaluation.get('clarity', 0)}/10")
            cols[3].metric("Completitud", f"{evaluation.get('completeness', 0)}/10")
            st.info(f"💬 {evaluation.get('reasoning', '')}")

        # Guardar en base de datos
        save_result(
            model_id=model_name,
            prompt=prompt,
            expected=expected,
            category=category,
            result=result,
            evaluation=evaluation,
        )

# --- Input ---
st.subheader("🧪 Crear prueba")
prompt = st.text_area("Escribe tu pregunta:", placeholder="¿Cuál es la capital de Francia?")
expected = st.text_input("Respuesta esperada (opcional):", placeholder="París")
category = st.selectbox("Categoría:", ["general", "matemáticas", "código", "creatividad"])

models_available = []
if os.getenv("OPENAI_API_KEY"):
    models_available.append("GPT-4o Mini")
if os.getenv("GOOGLE_API_KEY"):
    models_available.append("Gemini 2.0 Flash")

selected_models = st.multiselect("Modelos a comparar:", models_available, default=models_available)
run_btn = st.button("▶ Ejecutar benchmark", type="primary")

# --- Sección de datasets ---
st.divider()
st.subheader("📂 Ejecutar dataset completo")

datasets = get_available_datasets()
if datasets:
    selected_dataset = st.selectbox("Selecciona un dataset:", datasets)
    max_cases = st.slider("Número de preguntas a ejecutar:", 1, 10, 3)
    dataset_models = st.multiselect(
        "Modelos para el dataset:",
        models_available,
        default=models_available[:1],
        key="dataset_models"
    )
    run_dataset_btn = st.button("▶ Ejecutar dataset", type="secondary")

    if run_dataset_btn and dataset_models:
        dataset_path = os.path.join(
            os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            "data", "datasets", selected_dataset
        )
        cases = load_dataset(dataset_path)[:max_cases]
        judge_fn = call_openai if os.getenv("OPENAI_API_KEY") else call_gemini

        st.markdown(f"**Ejecutando {len(cases)} preguntas con {len(dataset_models)} modelos...**")
        progress = st.progress(0)
        results_container = st.container()

        for i, case in enumerate(cases):
            with results_container:
                st.markdown(f"**❓ {case.prompt}**")
                cols = st.columns(len(dataset_models))
                for j, model_name in enumerate(dataset_models):
                    with cols[j]:
                        with st.spinner(f"{model_name}..."):
                            if model_name == "GPT-4o Mini":
                                result = call_openai(case.prompt)
                            else:
                                result = call_gemini(case.prompt)

                        if result["error"]:
                            st.error(f"Error: {result['error'][:100]}")
                        else:
                            st.metric("⏱", f"{result['latency_ms']:.0f} ms")
                            st.write(result["content"][:200] + "..." if len(result["content"]) > 200 else result["content"])
                            evaluation = evaluate_response(judge_fn, case.prompt, result["content"], case.expected)
                            st.metric("Score", f"{evaluation.get('score', 0)}/10")
                            save_result(model_name, case.prompt, case.expected,
                                      case.category, result, evaluation)
            progress.progress((i + 1) / len(cases))

        st.success(f"✅ Dataset completado. {len(cases)} preguntas procesadas.")
else:
    st.info("No hay datasets disponibles en data/datasets/")

# --- Resultados ---
if run_btn and prompt:
    if not selected_models:
        st.error("Selecciona al menos un modelo.")
    else:
        st.subheader("📋 Resultados")
        judge_fn = call_openai if os.getenv("OPENAI_API_KEY") else call_gemini

        if "GPT-4o Mini" in selected_models:
            with st.spinner("Consultando GPT-4o Mini..."):
                result = call_openai(prompt)
            render_model_result("GPT-4o Mini", result, judge_fn, prompt, expected, category)

        if "Gemini 2.0 Flash" in selected_models:
            with st.spinner("Consultando Gemini 2.0 Flash..."):
                result = call_gemini(prompt)
            render_model_result("Gemini 2.0 Flash", result, judge_fn, prompt, expected, category)

# --- Historial y Visualizaciones ---
st.divider()
st.subheader("📜 Historial y Análisis")

history = get_history()
stats = get_stats_by_model()

if not history:
    st.info("Aún no hay resultados guardados. Ejecuta tu primer benchmark.")
else:
    # --- Estadísticas por modelo ---
    if stats:
        st.markdown("### 📊 Estadísticas por modelo")
        st.table({
            "Modelo": [r[0] for r in stats],
            "Pruebas": [r[1] for r in stats],
            "Latencia Prom.": [f"{r[2]} ms" for r in stats],
            "Tokens Prom.": [r[3] for r in stats],
            "Costo Prom.": [f"${r[4]}" for r in stats],
            "Score Prom.": [f"{r[5]}/10" if r[5] else "N/A" for r in stats],
        })

        # --- Radar Chart ---
        st.markdown("### 🎯 Comparativa de modelos")
        col1, col2 = st.columns(2)

        with col1:
            fig_radar = go.Figure()
            categories = ["Score", "Latencia inv.", "Eficiencia tokens"]
            for r in stats:
                model = r[0]
                score = r[5] or 0
                latencia_inv = max(0, 10 - (r[2] / 500 * 10)) if r[2] else 0
                eficiencia = max(0, 10 - (r[3] / 1000 * 10)) if r[3] else 0
                fig_radar.add_trace(go.Scatterpolar(
                    r=[score, latencia_inv, eficiencia],
                    theta=categories,
                    fill='toself',
                    name=model
                ))
            fig_radar.update_layout(
                polar=dict(radialaxis=dict(range=[0, 10])),
                title="Radar de rendimiento",
                height=350,
            )
            st.plotly_chart(fig_radar, use_container_width=True)

        with col2:
            # --- Barras de latencia ---
            fig_bar = go.Figure()
            fig_bar.add_trace(go.Bar(
                x=[r[0] for r in stats],
                y=[r[2] for r in stats],
                marker_color=["#4F8EF7", "#F76B4F", "#4FF7A0"],
                text=[f"{r[2]} ms" for r in stats],
                textposition="auto",
            ))
            fig_bar.update_layout(
                title="Latencia promedio por modelo",
                yaxis_title="Milisegundos",
                height=350,
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # --- Gráfica de costo vs score ---
        st.markdown("### 💰 Costo vs Calidad")
        fig_scatter = go.Figure()
        for r in stats:
            if r[5]:
                fig_scatter.add_trace(go.Scatter(
                    x=[r[4]],
                    y=[r[5]],
                    mode="markers+text",
                    marker=dict(size=20),
                    text=[r[0]],
                    textposition="top center",
                    name=r[0],
                ))
        fig_scatter.update_layout(
            title="Costo promedio vs Score promedio",
            xaxis_title="Costo USD por consulta",
            yaxis_title="Score promedio /10",
            height=350,
        )
        st.plotly_chart(fig_scatter, use_container_width=True)

    # --- Tendencia en el tiempo ---
    if len(history) > 1:
        st.markdown("### 📈 Tendencia de scores en el tiempo")
        df = pd.DataFrame(history, columns=[
            "timestamp", "model_id", "category", "prompt",
            "latency_ms", "total_tokens", "cost_usd", "score"
        ])
        df = df[df["score"].notna()]
        if not df.empty:
            fig_line = px.line(
                df,
                x="timestamp",
                y="score",
                color="model_id",
                markers=True,
                title="Evolución del score por modelo",
                labels={"timestamp": "Fecha", "score": "Score", "model_id": "Modelo"},
            )
            fig_line.update_layout(height=350)
            st.plotly_chart(fig_line, use_container_width=True)

    # --- Historial detallado ---
  # --- Exportar resultados ---
st.markdown("### 💾 Exportar resultados")
col_export1, col_export2 = st.columns(2)

with col_export1:
    if st.button("📥 Descargar CSV"):
        all_results = get_all_results_for_export()
        if all_results:
            df_export = pd.DataFrame(all_results, columns=[
                "Fecha", "Modelo", "Categoría", "Pregunta", "Esperado",
                "Respuesta", "Tokens entrada", "Tokens salida", "Latencia ms",
                "Costo USD", "Score", "Precisión", "Claridad", "Completitud", "Razonamiento"
            ])
            csv = df_export.to_csv(index=False, encoding="utf-8-sig")
            st.download_button(
                label="⬇️ Confirmar descarga CSV",
                data=csv,
                file_name="benchmark_resultados.csv",
                mime="text/csv",
            )
        else:
            st.warning("No hay resultados para exportar.")

with col_export2:
    if st.button("🗑️ Limpiar historial"):
        conn = __import__('sqlite3').connect(__import__('src.database', fromlist=['DB_PATH']).DB_PATH)
        conn.execute("DELETE FROM results")
        conn.commit()
        conn.close()
        st.success("✅ Historial limpiado.")
        st.rerun()
    st.table({
        "Fecha": [r[0][:16].replace("T", " ") for r in history],
        "Modelo": [r[1] for r in history],
        "Categoría": [r[2] for r in history],
        "Pregunta": [r[3][:40] + "..." if len(r[3]) > 40 else r[3] for r in history],
        "Latencia": [f"{r[4]:.0f} ms" for r in history],
        "Tokens": [r[5] for r in history],
        "Score": [f"{r[7]}/10" if r[7] else "N/A" for r in history],
    })
    
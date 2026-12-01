import streamlit as st

# --- CONFIGURACIÓN DE PÁGINA (debe ser la primera instrucción de Streamlit) ---
st.set_page_config(page_title="CCL Logistics IA", page_icon="🚚", layout="wide")

# --- PANTALLA DE CARGA A PANTALLA COMPLETA ---
# Se muestra ANTES de los imports pesados, solo en la primera carga de cada sesión.
PANTALLA_CARGA = """
<style>
@keyframes ccl-giro { to { transform: rotate(360deg); } }
@keyframes ccl-pulso { 0%,100% { opacity: .45; } 50% { opacity: 1; } }
#ccl-loader {
    position: fixed; inset: 0; z-index: 999999;
    background: #FFFFFF; color: #111827;
    display: flex; flex-direction: column;
    align-items: center; justify-content: center; gap: 18px;
    font-family: sans-serif; text-align: center;
}
#ccl-loader .rueda {
    width: 64px; height: 64px; border-radius: 50%;
    border: 6px solid #E5E7EB; border-top-color: #FFCC00;
    animation: ccl-giro 1s linear infinite;
}
#ccl-loader h2 { margin: 0; font-size: 1.6rem; }
#ccl-loader p { margin: 0; color: #6B7280; animation: ccl-pulso 1.6s ease-in-out infinite; }
</style>
<div id="ccl-loader">
    <div class="rueda"></div>
    <h2>🚚 CCL Logistics IA</h2>
    <p>Cargando el sistema… la primera vez puede tardar hasta un minuto.</p>
</div>
"""

cargando = st.empty()
if "app_lista" not in st.session_state:
    cargando.markdown(PANTALLA_CARGA, unsafe_allow_html=True)

from google import genai
from google.genai import types
from dotenv import load_dotenv
import os
import psycopg2
from psycopg2 import pool as pgpool
from psycopg2.extras import execute_values
from contextlib import contextmanager
from pathlib import Path
from pypdf import PdfReader
import asyncio
import re
from fastmcp import Client
from fastmcp.client.transports import PythonStdioTransport
from langfuse import observe
import uuid
import nest_asyncio
import pandas as pd

# Aplicar nest_asyncio para evitar conflictos en la nube (Render)
nest_asyncio.apply()

# --- CARGAR CSS EXTERNO ---
def load_css(file_name):
    try:
        with open(file_name, encoding="utf-8") as f:
            st.markdown(f'<style>{f.read()}</style>', unsafe_allow_html=True)
    except FileNotFoundError:
        pass

load_css('styles/style.css')

# --- VARIABLES DE ENTORNO Y CLIENTES ---
load_dotenv()
client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
MODELOS = ["gemini-3.6-flash", "gemini-3.5-flash-lite"]
DB_URL = os.getenv("SUPABASE_DB_URL")
MAX_RONDAS_HERRAMIENTAS = 5

# Ruta absoluta al servidor MCP (evita fallos según desde dónde arranque Render)
# IMPORTANTE: no lo llames "mcp.py": taparía el paquete "mcp" que usa fastmcp.
MCP_SERVER = str(Path(__file__).parent / "servidor_mcp.py")

if not DB_URL:
    cargando.empty()
    st.error("Falta la variable de entorno SUPABASE_DB_URL.")
    st.stop()


# --- ARRANQUE DEL SISTEMA (se ejecuta UNA vez por servidor, con aviso de carga) ---
@st.cache_resource(
    show_spinner="🚚 Iniciando sistema CCL… la primera carga puede tardar hasta un minuto."
)
def iniciar_sistema():
    p = pgpool.ThreadedConnectionPool(
        1, 5, dsn=DB_URL, connect_timeout=10,
        keepalives=1, keepalives_idle=30, keepalives_interval=10, keepalives_count=3,
    )
    # Verifica la conexión de entrada para fallar rápido y con mensaje claro
    conn = p.getconn()
    try:
        with conn.cursor() as cur:
            cur.execute("SELECT 1")
        conn.rollback()
    finally:
        p.putconn(conn)
    return p


try:
    iniciar_sistema()
except Exception as e:
    cargando.empty()
    st.error(f"No se pudo conectar con la base de datos: {e}")
    st.stop()


@contextmanager
def db(commit=False):
    """Cursor desde el pool; reconecta si la conexión estaba caída."""
    p = iniciar_sistema()
    conn = p.getconn()
    try:
        try:
            with conn.cursor() as c:
                c.execute("SELECT 1")
        except psycopg2.Error:
            p.putconn(conn, close=True)
            conn = p.getconn()
        with conn.cursor() as cur:
            yield cur
        if commit:
            conn.commit()
        else:
            conn.rollback()
    except Exception:
        try:
            conn.rollback()
        except Exception:
            pass
        raise
    finally:
        p.putconn(conn)


# --- CONSULTAS CACHEADAS (antes se repetían en cada interacción) ---
@st.cache_data(ttl=60, show_spinner="Cargando resumen de operaciones…")
def resumen_operaciones():
    with db() as cur:
        cur.execute("SELECT estado, COUNT(*) FROM guias_envio GROUP BY estado")
        rows = cur.fetchall()
    return pd.DataFrame(rows, columns=["estado", "cantidad"])


@st.cache_data(ttl=60)
def hay_documentos():
    with db() as cur:
        cur.execute("SELECT EXISTS (SELECT 1 FROM documentos)")
        return cur.fetchone()[0]


# --- ESTADO DE LA SESIÓN ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8].upper()
if "mensajes" not in st.session_state:
    st.session_state.mensajes = []
if "mapa_coords" not in st.session_state:
    st.session_state.mapa_coords = None
if "_status" not in st.session_state:
    st.session_state["_status"] = None


def _estado(msg):
    """Actualiza el aviso de progreso del chat (si hay uno activo)."""
    s = st.session_state.get("_status")
    if s is not None:
        s.update(label=msg)


# --- FUNCIÓN GUARDRAIL (SEGURIDAD) ---
def validar_seguridad(texto):
    palabras_prohibidas = ["hackear", "bomba", "matar", "estafa", "robar", "ilegal", "contraseña"]
    texto_lower = texto.lower()
    for palabra in palabras_prohibidas:
        if palabra in texto_lower:
            return False
    return True


# --- SIDEBAR (PANEL DE CONTROL) ---
with st.sidebar:
    st.title("⚙️ Panel de Control")
    st.markdown("---")

    # Gráfico de Operaciones
    st.markdown("**Resumen de Operaciones:**")
    try:
        df = resumen_operaciones()
        if not df.empty:
            st.bar_chart(df.set_index('estado'), color="#FFCC00")
    except Exception:
        st.warning("No se pudo cargar el gráfico.")

    st.markdown("---")

    st.markdown("**Estado del Sistema:** 🟢 Operativo")
    st.markdown("**Cliente:** CCL Logística y Transporte")

    st.markdown("---")
    st.markdown("**Ajustes del Agente:**")
    temperatura = st.slider("Temperatura (Creatividad)", 0.0, 1.0, 0.2, 0.1, help="0.0 es preciso, 1.0 es creativo.")

    st.markdown("---")
    st.markdown("**Acciones Rápidas:**")

    if st.button("🧹 Nueva Consulta (Limpiar Chat)", use_container_width=True):
        st.session_state.mensajes = []
        st.session_state.mapa_coords = None
        st.rerun()

    st.markdown("---")
    st.markdown("**ID de Sesión:**")
    st.code(st.session_state.session_id, language="text")

    st.link_button("📊 Ver Trazas en Langfuse", "https://cloud.langfuse.com", use_container_width=True)

    if len(st.session_state.mensajes) > 0:
        texto_exportar = "=== REPORTE DE CONVERSACIÓN - CCL LOGISTICS IA ===\n\n"
        for m in st.session_state.mensajes:
            texto_exportar += f"[{m['role'].upper()}]: {m['content']}\n\n"

        st.download_button(
            label="📥 Descargar Conversación",
            data=texto_exportar,
            file_name=f"reporte_ccl_{st.session_state.session_id}.txt",
            mime="text/plain",
            use_container_width=True
        )

    st.markdown("---")
    st.caption("Desarrollado para prueba técnica - CCL S.A.")

# --- QUITAR LA PANTALLA DE CARGA: ya todo está listo ---
cargando.empty()
st.session_state["app_lista"] = True

# --- INTERFAZ PRINCIPAL ---
st.title("CCL Logistics IA")
st.markdown("<p style='text-align: center; margin-bottom: 1rem; color: #6B7280;'>Plataforma inteligente para consulta de guías y operaciones logísticas.</p>", unsafe_allow_html=True)

# --- MÉTRICAS DE IMPACTO ---
col1, col2, col3, col4 = st.columns(4)
with col1:
    st.metric(label="Consultas", value=len(st.session_state.mensajes) // 2)
with col2:
    st.metric(label="Motor IA", value="Gemini 3.6")
with col3:
    st.metric(label="Base de Datos", value="Supabase")
with col4:
    st.metric(label="Observabilidad", value="Langfuse")

# --- BOTÓN DE AYUDA CON GUÍAS DE EJEMPLO ---
with st.expander("❓ ¿Necesitas ayuda? (Guías de ejemplo y Cómo usar)", expanded=False):
    st.markdown("""
    **Bienvenido al Asistente Virtual de CCL.** Aquí tienes algunas cosas que puedes hacer:

    *   **Consultar una guía:** Pregúntale por el estado de una guía específica.
    *   **Conocer la ubicación:** El agente te mostrará un mapa con la ubicación de la guía.
    *   **Políticas de la empresa:** Si subes un documento en la sección "Cargar Documento", puedes preguntarle sobre sus políticas.

    **Guías de prueba disponibles en el sistema:**
    *   `CCL-1020` (En tránsito - Bogotá)
    *   `CCL-3040` (Entregado - Medellín)
    *   `CCL-5050` (Retrasado - Barranquilla)
    *   `CCL-7070` (Entregado - Cali)
    *   `CCL-8080` (En tránsito - Pereira)
    *   `CCL-9090` (En bodega - Bogotá)
    *   `CCL-2020` (Retrasado - Bucaramanga)
    *   `CCL-3030` (Entregado - Bello)
    *   `CCL-4040` (En tránsito - Cúcuta)
    *   `CCL-6060` (En tránsito - Santa Marta)

    *Tip: Puedes probar preguntando "¿Cuál es el estado de la guía CCL-2020?"*
    """)

st.divider()

# --- LÓGICA RAG EN SUPABASE (SUBIDA DE DOCUMENTOS) ---
with st.expander("📂 Cargar Documento de Políticas o FAQs (Opcional)", expanded=False):
    archivo = st.file_uploader("Sube un archivo PDF o TXT", type=["pdf", "txt"])
    if archivo is not None and st.button("Procesar y Guardar en Supabase"):
        with st.spinner("Extrayendo texto y generando vectores… esto puede tardar según el tamaño del documento."):
            try:
                if archivo.type == "application/pdf":
                    reader = PdfReader(archivo)
                    paginas = [p.extract_text() for p in reader.pages]
                    texto = "\n".join(p for p in paginas if p)
                else:
                    texto = archivo.read().decode("utf-8")

                fragmentos = [texto[i:i+500] for i in range(0, len(texto), 500)]
                if not fragmentos:
                    st.warning("El documento no contiene texto.")
                else:
                    # Un solo llamado por lotes en vez de uno por fragmento
                    embeddings_generados = []
                    for i in range(0, len(fragmentos), 50):
                        lote = fragmentos[i:i+50]
                        result = client.models.embed_content(
                            model="gemini-embedding-001",
                            contents=lote,
                            config=types.EmbedContentConfig(output_dimensionality=768)
                        )
                        embeddings_generados.extend(e.values for e in result.embeddings)

                    with db(commit=True) as cur:
                        cur.execute("TRUNCATE TABLE documentos;")
                        data = list(zip(fragmentos, embeddings_generados))
                        execute_values(cur, "INSERT INTO documentos (contenido, embedding) VALUES %s", data, template="(%s, %s::vector)")
                    hay_documentos.clear()
                    st.success(f"✅ ¡Éxito! {len(fragmentos)} fragmentos guardados en Supabase.")
            except Exception as e:
                st.error(f"Error guardando en Supabase: {e}")

st.divider()

# --- HISTORIAL DE CHAT ---
for mensaje in st.session_state.mensajes:
    with st.chat_message(mensaje["role"]):
        st.markdown(mensaje["content"])


# --- LLAMADA A GEMINI CON FALLBACK ---
def generar(contents, config):
    for modelo in MODELOS:
        try:
            return client.models.generate_content(model=modelo, contents=contents, config=config)
        except Exception as e:
            print(f"Modelo {modelo} falló: {e}")
    return None


# --- FUNCIÓN OBSERVADA POR LANGFUSE (CON MEMORIA) ---
@observe()
def consultar_agente_con_memoria(historial_mensajes, temp):
    ultima_pregunta = historial_mensajes[-1]["content"]

    # 1. RAG (Supabase) — se omite si no hay documentos cargados
    contexto_rag = ""
    try:
        if hay_documentos():
            _estado("📚 Buscando en las políticas de CCL…")
            res = client.models.embed_content(
                model="gemini-embedding-001",
                contents=ultima_pregunta,
                config=types.EmbedContentConfig(output_dimensionality=768)
            )
            query_embedding = res.embeddings[0].values
            with db() as cur:
                cur.execute("SELECT contenido FROM match_documentos(%s::vector, 0.5, 2)", (query_embedding,))
                resultados = cur.fetchall()
            if resultados:
                contexto_rag = "\n\n".join([r[0] for r in resultados])
    except Exception as e:
        print(f"Error en RAG: {e}")

    # 2. MCP (Inyección explícita de variables de entorno)
    env_vars = {
        "SUPABASE_URL": os.getenv("SUPABASE_URL"),
        "SUPABASE_KEY": os.getenv("SUPABASE_KEY"),
        "SUPABASE_DB_URL": os.getenv("SUPABASE_DB_URL"),
        "PATH": os.getenv("PATH", "")
    }
    transport = PythonStdioTransport(MCP_SERVER, env=env_vars)
    mcp_client = Client(transport)

    async def procesar_agente():
        _estado("🔌 Conectando con las herramientas de CCL…")
        async with mcp_client:
            mcp_tools = await mcp_client.list_tools()
            gemini_tools = []
            for t in mcp_tools:
                schema_limpio = dict(t.inputSchema)
                schema_limpio.pop("additionalProperties", None)
                gemini_tools.append(types.FunctionDeclaration(
                    name=t.name, description=t.description, parameters=schema_limpio
                ))

            system_prompt = f"""Eres un asistente virtual avanzado de CCL (Logística y Transporte).
Tienes acceso a una base de datos de guías y a un sistema de memoria a largo plazo inspirado en Hermes Agent.

Contexto RAG de políticas: {contexto_rag if contexto_rag else "N/A"}

INSTRUCCIONES:
1. Si el usuario pregunta por una guía, usa 'consultar_estado_guia'.
2. ANTES de responder algo complejo, usa 'consultar_habilidades' para ver si ya has resuelto algo similar en el pasado.
3. Si resuelves un problema nuevo o das una recomendación valiosa (ej. cómo manejar un retraso), usa 'guardar_habilidad' para recordar esta estrategia en el futuro.
4. Sé profesional, corporativo y proactivo."""

            # Convertir historial al formato de Gemini
            contents = []
            for msg in historial_mensajes:
                role = "user" if msg["role"] == "user" else "model"
                contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))

            config = types.GenerateContentConfig(
                tools=[types.Tool(function_declarations=gemini_tools)],
                system_instruction=system_prompt,
                temperature=temp
            )

            # Bucle: el modelo puede encadenar varias herramientas
            # (p. ej. consultar_habilidades -> consultar_estado_guia -> predecir_retraso)
            for _ in range(MAX_RONDAS_HERRAMIENTAS):
                _estado("🧠 Analizando tu consulta…")
                response = generar(contents, config)
                if response is None:
                    return "Servidores de Google saturados. Intenta de nuevo."

                if not response.function_calls:
                    return response.text

                contents.append(response.candidates[0].content)
                partes_respuesta = []
                for fc in response.function_calls:
                    _estado(f"🔎 Ejecutando: {fc.name}…")
                    resultado_mcp = await mcp_client.call_tool(fc.name, fc.args or {})
                    resultado_str = "".join(getattr(c, "text", "") for c in resultado_mcp.content)

                    match_lat = re.search(r"Lat: ([\-0-9.]+?)(?:\s|$|\])", resultado_str)
                    match_lng = re.search(r"Lng: ([\-0-9.]+?)(?:\s|$|\])", resultado_str)
                    if match_lat and match_lng:
                        try:
                            lat = float(match_lat.group(1).rstrip('.'))
                            lng = float(match_lng.group(1).rstrip('.'))
                            st.session_state.mapa_coords = {"lat": [lat], "lon": [lng]}
                        except ValueError:
                            pass

                    partes_respuesta.append(
                        types.Part.from_function_response(name=fc.name, response={'result': resultado_str})
                    )
                contents.append(types.Content(role="user", parts=partes_respuesta))

            # Se agotaron las rondas: se pide la respuesta final sin más herramientas
            _estado("✍️ Redactando respuesta…")
            final = generar(contents, types.GenerateContentConfig(system_instruction=system_prompt, temperature=temp))
            return final.text if final else "Error al redactar respuesta."

    return asyncio.run(procesar_agente())


# --- CHAT INPUT CON GUARDRAIL ---
if prompt := st.chat_input("Pregunta por una guía (ej. CCL-1020) o consulta políticas..."):
    if not validar_seguridad(prompt):
        st.error("🚫 Por políticas de seguridad de CCL, no puedo procesar esta solicitud.")
    else:
        st.session_state.mensajes.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            respuesta_final, error = None, None
            with st.status("⏳ Consultando sistema CCL… puede tardar unos segundos", expanded=False) as status:
                st.session_state["_status"] = status
                try:
                    st.session_state.mapa_coords = None
                    respuesta_final = consultar_agente_con_memoria(st.session_state.mensajes, temperatura)
                    status.update(label="✅ Listo", state="complete")
                except Exception as e:
                    error = e
                    status.update(label="❌ Ocurrió un error", state="error")
                finally:
                    st.session_state["_status"] = None

            if error is not None:
                st.error(f"Error: {error}")
            else:
                st.markdown(respuesta_final)
                st.session_state.mensajes.append({"role": "assistant", "content": respuesta_final})

                if st.session_state.get("mapa_coords"):
                    st.markdown("### 📍 Ubicación de la guía")
                    st.map(st.session_state.mapa_coords, zoom=6, use_container_width=True)
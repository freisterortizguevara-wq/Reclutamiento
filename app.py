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
import threading
import time
import altair as alt
import pydeck as pdk
from fastmcp.exceptions import ToolError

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
client = genai.Client(
    api_key=os.getenv("GEMINI_API_KEY"),
    http_options=types.HttpOptions(timeout=30000),  # 30 s máx. por llamada
)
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


# --- GRÁFICO DE OPERACIONES ---
COLORES_ESTADO = {
    "entregado": "#16A34A",
    "en tránsito": "#FFCC00",
    "en transito": "#FFCC00",
    "retrasado": "#DC2626",
    "en bodega": "#6B7280",
}


def grafico_operaciones(df):
    df = df.copy()
    df["color"] = df["estado"].str.strip().str.lower().map(COLORES_ESTADO).fillna("#3B82F6")
    maximo = max(int(df["cantidad"].max()), 1)
    base = alt.Chart(df).encode(
        y=alt.Y("estado:N", sort="-x", title=None,
                axis=alt.Axis(labelFontSize=13, ticks=False, domain=False)),
        x=alt.X("cantidad:Q", title=None, axis=None,
                scale=alt.Scale(domain=[0, maximo * 1.3])),
    )
    barras = base.mark_bar(cornerRadiusEnd=8, size=28).encode(
        color=alt.Color("color:N", scale=None),
        tooltip=[alt.Tooltip("estado:N", title="Estado"),
                 alt.Tooltip("cantidad:Q", title="Guías")],
    )
    textos = base.mark_text(align="left", dx=8, fontSize=15, fontWeight="bold").encode(
        text="cantidad:Q"
    )
    return (barras + textos).properties(height=46 * len(df) + 10).configure_view(strokeWidth=0)


# --- SERVIDOR MCP PERSISTENTE (un solo proceso, reutilizado en todas las consultas) ---
GUIA_RE = re.compile(r"\bCCL-\d{3,6}\b", re.IGNORECASE)


class McpRunner:
    """Mantiene UN cliente MCP abierto en un hilo con su propio event loop."""

    def __init__(self, ruta, env):
        self.ruta, self.env = ruta, env
        self.client = None
        self.tools = None
        self.loop = asyncio.new_event_loop()
        self._lock = asyncio.Lock()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()

    async def _asegurar(self):
        async with self._lock:
            if self.client is None:
                cliente = Client(PythonStdioTransport(self.ruta, env=self.env))
                await cliente.__aenter__()
                self.client = cliente
                self.tools = await cliente.list_tools()

    async def _reiniciar(self):
        async with self._lock:
            if self.client is not None:
                try:
                    await self.client.__aexit__(None, None, None)
                except Exception:
                    pass
                self.client = None

    async def _llamar(self, nombre, args):
        await self._asegurar()
        r = await self.client.call_tool(nombre, args)
        return "".join(getattr(c, "text", "") for c in r.content)

    async def _llamar_varias(self, llamadas):
        await self._asegurar()
        res = await asyncio.gather(*[self._llamar(n, a) for n, a in llamadas], return_exceptions=True)
        salida = []
        for r in res:
            if isinstance(r, ToolError):
                salida.append(f"Error de herramienta: {r}")
            elif isinstance(r, Exception):
                raise r  # conexión rota: lo maneja el reintento
            else:
                salida.append(r)
        return salida

    def _ejecutar(self, coro, timeout=90):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    def _con_reintento(self, fabrica):
        try:
            return self._ejecutar(fabrica())
        except Exception as e:
            print(f"MCP: reconectando por {type(e).__name__}: {e}")
            self._ejecutar(self._reiniciar())  # reconecta y reintenta una vez
            return self._ejecutar(fabrica())

    def list_tools(self):
        async def _lista():
            await self._asegurar()
            return self.tools
        return self._con_reintento(_lista)

    def call_many(self, llamadas):
        return self._con_reintento(lambda: self._llamar_varias(llamadas))


@st.cache_resource(show_spinner=False)
def get_mcp():
    env_vars = {
        "SUPABASE_URL": os.getenv("SUPABASE_URL"),
        "SUPABASE_KEY": os.getenv("SUPABASE_KEY"),
        "SUPABASE_DB_URL": os.getenv("SUPABASE_DB_URL"),
        "PATH": os.getenv("PATH", "")
    }
    return McpRunner(MCP_SERVER, env_vars)


# --- MAPA INTERACTIVO ---
ESTILOS_MAPA = {"Claro": "light", "Oscuro": "dark", "Calles": "road"}


def color_estado(estado):
    e = (estado or "").strip().lower()
    if "retras" in e:
        return [220, 38, 38], "🔴"
    if "entreg" in e:
        return [22, 163, 74], "🟢"
    if "bodega" in e:
        return [107, 114, 128], "⚪"
    if "tr" in e and "nsito" in e:
        return [255, 204, 0], "🟡"
    return [59, 130, 246], "🔵"


def _campo(patron, texto, defecto="—"):
    m = re.search(patron, texto, re.S)
    return m.group(1).strip() if m else defecto


def actualizar_mapa(texto):
    """Extrae los datos de una guía (con Lat/Lng) y los guarda para dibujar el marcador."""
    if "Guía " not in texto:
        return
    lat = re.search(r"Lat:\s*(-?\d+(?:\.\d+)?)", texto)
    lng = re.search(r"Lng:\s*(-?\d+(?:\.\d+)?)", texto)
    if not (lat and lng):
        return
    try:
        lat_f, lng_f = float(lat.group(1)), float(lng.group(1))
    except ValueError:
        return
    if not (-90 <= lat_f <= 90 and -180 <= lng_f <= 180):
        return
    guia = {
        "numero": _campo(r"Guía ([^:]+):", texto, "Guía"),
        "destinatario": _campo(r"Destinatario (.+?) - Estado:", texto),
        "estado": _campo(r"Estado: (.+?)\. Ubicación:", texto),
        "ubicacion": _campo(r"Ubicación: (.+?)\. Entrega:", texto),
        "entrega": _campo(r"Entrega: (.+?)\. Lat:", texto),
        "lat": lat_f,
        "lon": lng_f,
    }
    guias = st.session_state.setdefault("mapa_guias", [])
    if all(g["numero"] != guia["numero"] for g in guias):
        guias.append(guia)
    st.session_state["mapa_abierto"] = True


def construir_mapa(guias, estilo):
    filas = []
    for g in guias:
        rgb, _ = color_estado(g["estado"])
        filas.append({**g, "color": rgb + [235], "halo": rgb + [70]})
    df = pd.DataFrame(filas)

    # Vista: ajusta el zoom para que se vean todos los marcadores
    if len(df) == 1:
        vista = pdk.ViewState(latitude=float(df["lat"][0]), longitude=float(df["lon"][0]), zoom=9, pitch=0)
    else:
        try:
            vista = pdk.data_utils.compute_view(df[["lon", "lat"]].values.tolist(), view_proportion=0.85)
            vista.zoom = min(float(vista.zoom), 9)
        except Exception:
            vista = pdk.ViewState(latitude=float(df["lat"].mean()), longitude=float(df["lon"].mean()), zoom=5)

    color_texto = [255, 255, 255] if estilo == "Oscuro" else [17, 24, 39]
    capas = [
        pdk.Layer(  # halo suave alrededor del marcador
            "ScatterplotLayer", data=df, get_position="[lon, lat]",
            get_radius=15000, get_fill_color="halo",
            radius_min_pixels=20, radius_max_pixels=70,
        ),
        pdk.Layer(  # marcador principal
            "ScatterplotLayer", data=df, get_position="[lon, lat]",
            get_radius=6000, get_fill_color="color",
            stroked=True, get_line_color=[255, 255, 255], line_width_min_pixels=3,
            radius_min_pixels=10, radius_max_pixels=26, pickable=True,
        ),
        pdk.Layer(  # etiqueta con el número de guía
            "TextLayer", data=df, get_position="[lon, lat]", get_text="numero",
            get_size=16, get_color=color_texto, get_pixel_offset=[0, -34],
            get_text_anchor="'middle'", get_alignment_baseline="'bottom'",
        ),
    ]
    tooltip = {
        "html": "<b>{numero}</b><br/>Estado: {estado}<br/>📍 {ubicacion}<br/>👤 {destinatario}<br/>📅 Entrega: {entrega}",
        "style": {"backgroundColor": "#111827", "color": "white", "fontSize": "13px", "borderRadius": "8px"},
    }
    return pdk.Deck(
        layers=capas, initial_view_state=vista, tooltip=tooltip,
        map_provider="carto", map_style=ESTILOS_MAPA.get(estilo, "light"),
    )


def _cerrar_mapa():
    st.session_state["mapa_abierto"] = False


def _alternar_tamano_mapa():
    st.session_state["mapa_grande"] = not st.session_state.get("mapa_grande", False)


def mostrar_mapa():
    guias = st.session_state.get("mapa_guias") or []
    if not guias or not st.session_state.get("mapa_abierto"):
        return
    grande = st.session_state.get("mapa_grande", False)
    with st.container(border=True):
        c_titulo, c_tamano, c_cerrar = st.columns([5, 1.4, 1.2])
        c_titulo.markdown("### 📍 Ubicación de la guía" if len(guias) == 1 else "### 📍 Ubicación de las guías")
        c_tamano.button("⤡ Reducir" if grande else "⛶ Ampliar", key="mapa_btn_tamano",
                        on_click=_alternar_tamano_mapa, width="stretch")
        c_cerrar.button("✖ Cerrar", key="mapa_btn_cerrar", on_click=_cerrar_mapa, width="stretch")

        estilo = st.radio("Estilo del mapa", list(ESTILOS_MAPA), horizontal=True, key="mapa_estilo")
        for g in guias:
            _, emoji = color_estado(g["estado"])
            st.markdown(f"{emoji} **{g['numero']}** · {g['estado']} · 📍 {g['ubicacion']} · 📅 Entrega: {g['entrega']}")
        try:
            st.pydeck_chart(construir_mapa(guias, estilo), height=620 if grande else 400)
        except Exception as e:
            print(f"Mapa avanzado falló, uso mapa simple: {e}")
            st.map(pd.DataFrame({"lat": [g["lat"] for g in guias], "lon": [g["lon"] for g in guias]}), zoom=6)


# --- ESTADO DE LA SESIÓN ---
if "session_id" not in st.session_state:
    st.session_state.session_id = str(uuid.uuid4())[:8].upper()
if "mensajes" not in st.session_state:
    st.session_state.mensajes = []
if "mapa_guias" not in st.session_state:
    st.session_state.mapa_guias = []
if "mapa_abierto" not in st.session_state:
    st.session_state.mapa_abierto = False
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
            st.metric("Total de guías", int(df["cantidad"].sum()))
            st.altair_chart(grafico_operaciones(df), width="stretch")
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

    if st.button("🧹 Nueva Consulta (Limpiar Chat)", width="stretch"):
        st.session_state.mensajes = []
        st.session_state.mapa_guias = []
        st.session_state.mapa_abierto = False
        st.rerun()

    st.markdown("---")
    st.markdown("**ID de Sesión:**")
    st.code(st.session_state.session_id, language="text")

    st.link_button("📊 Ver Trazas en Langfuse", "https://cloud.langfuse.com", width="stretch")

    if len(st.session_state.mensajes) > 0:
        texto_exportar = "=== REPORTE DE CONVERSACIÓN - CCL LOGISTICS IA ===\n\n"
        for m in st.session_state.mensajes:
            texto_exportar += f"[{m['role'].upper()}]: {m['content']}\n\n"

        st.download_button(
            label="📥 Descargar Conversación",
            data=texto_exportar,
            file_name=f"reporte_ccl_{st.session_state.session_id}.txt",
            mime="text/plain",
            width="stretch"
        )

    st.markdown("---")
    st.caption("Desarrollado para prueba técnica - CCL S.A.")

# --- PRECALENTAR EL SERVIDOR MCP (mientras se ve la pantalla de carga) ---
try:
    get_mcp().list_tools()
except Exception as e:
    print(f"No se pudo precalentar MCP: {e}")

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

# --- CONSULTAS RÁPIDAS (solo con el chat vacío) ---
def _preguntar(texto):
    st.session_state["prompt_pendiente"] = texto


if not st.session_state.mensajes:
    st.markdown("**⚡ Prueba una consulta rápida:**")
    ejemplos = [
        ("📦 Guía retrasada CCL-5050", "¿Cuál es el estado de la guía CCL-5050?"),
        ("🚚 Guía en tránsito CCL-1020", "¿Cuál es el estado de la guía CCL-1020?"),
        ("🔮 Riesgo de retraso CCL-2020", "¿Cuál es la probabilidad de que la guía CCL-2020 se retrase?"),
    ]
    for col, (etiqueta, texto_q) in zip(st.columns(3), ejemplos):
        col.button(etiqueta, key=f"rapida_{texto_q}", on_click=_preguntar, args=(texto_q,), width="stretch")

# --- HISTORIAL DE CHAT ---
for mensaje in st.session_state.mensajes:
    with st.chat_message(mensaje["role"]):
        st.markdown(mensaje["content"])


# --- LLAMADA A GEMINI CON FALLBACK ---
@st.cache_resource
def modelos_en_pausa():
    """Modelos que fallaron hace poco por saturación (se comparte entre sesiones)."""
    return {}


def generar(contents, config):
    pausa = modelos_en_pausa()
    ahora = time.time()
    # Primero los modelos sanos; los que fallaron hace poco quedan al final
    disponibles = [m for m in MODELOS if pausa.get(m, 0) <= ahora]
    orden = disponibles + [m for m in MODELOS if m not in disponibles]
    for modelo in orden:
        try:
            return client.models.generate_content(model=modelo, contents=contents, config=config)
        except Exception as e:
            print(f"Modelo {modelo} falló: {e}")
            if any(c in str(e) for c in ("503", "429", "UNAVAILABLE", "RESOURCE_EXHAUSTED", "timed out", "Timeout")):
                pausa[modelo] = ahora + 120  # no insistir con él durante 2 minutos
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

    # 2. MCP (proceso persistente: ya no se lanza uno nuevo en cada pregunta)
    _estado("🔌 Conectando con las herramientas de CCL…")
    mcp_runner = get_mcp()
    gemini_tools = []
    for t in mcp_runner.list_tools():
        schema_limpio = dict(getattr(t, "input_schema", None) or t.inputSchema)
        schema_limpio.pop("additionalProperties", None)
        gemini_tools.append(types.FunctionDeclaration(
            name=t.name, description=t.description, parameters=schema_limpio
        ))

    # 3. Atajo rápido: si la pregunta trae un número de guía, se consulta la guía
    #    y la memoria EN PARALELO, sin esperar a que Gemini lo pida (ahorra 1-3 llamadas a Gemini).
    guias = list(dict.fromkeys(g.upper() for g in GUIA_RE.findall(ultima_pregunta)))[:3]
    precargado = ""
    if guias:
        _estado(f"🔎 Consultando guía {', '.join(guias)}…")
        llamadas = [("consultar_habilidades", {})] + [
            ("consultar_estado_guia", {"numero_guia": g}) for g in guias
        ]
        resultados_pre = mcp_runner.call_many(llamadas)
        bloques = []
        for (nombre, _), res in zip(llamadas, resultados_pre):
            actualizar_mapa(res)
            bloques.append(f"[{nombre}] {res}")
        precargado = "\n".join(bloques)

    system_prompt = f"""Eres un asistente virtual avanzado de CCL (Logística y Transporte).
Tienes acceso a una base de datos de guías y a un sistema de memoria a largo plazo inspirado en Hermes Agent.

Contexto RAG de políticas: {contexto_rag if contexto_rag else "N/A"}

DATOS YA CONSULTADOS (no repitas estas llamadas, úsalos directamente):
{precargado if precargado else "N/A"}

INSTRUCCIONES:
1. Si el usuario pregunta por una guía y no está en los datos ya consultados, usa 'consultar_estado_guia'.
2. ANTES de responder algo complejo, revisa la memoria (ya consultada arriba o usa 'consultar_habilidades') para ver si ya has resuelto algo similar en el pasado.
3. Si resuelves un problema nuevo o das una recomendación valiosa (ej. cómo manejar un retraso), usa 'guardar_habilidad' para recordar esta estrategia en el futuro.
4. Sé profesional, corporativo y proactivo."""

    # Convertir historial al formato de Gemini
    recientes = historial_mensajes[-10:]
    while recientes and recientes[0]["role"] != "user":
        recientes = recientes[1:]
    contents = []
    for msg in recientes:
        role = "user" if msg["role"] == "user" else "model"
        contents.append(types.Content(role=role, parts=[types.Part.from_text(text=msg["content"])]))

    config = types.GenerateContentConfig(
        tools=[types.Tool(function_declarations=gemini_tools)],
        system_instruction=system_prompt,
        temperature=temp
    )

    # Bucle: el modelo puede encadenar varias herramientas
    for _ in range(MAX_RONDAS_HERRAMIENTAS):
        _estado("🧠 Analizando tu consulta…")
        response = generar(contents, config)
        if response is None:
            return "Servidores de Google saturados. Intenta de nuevo."

        if not response.function_calls:
            return response.text

        contents.append(response.candidates[0].content)
        llamadas = [(fc.name, fc.args or {}) for fc in response.function_calls]
        _estado(f"🔎 Ejecutando: {', '.join(n for n, _ in llamadas)}…")
        resultados = mcp_runner.call_many(llamadas)

        partes_respuesta = []
        for (nombre, _), resultado_str in zip(llamadas, resultados):
            actualizar_mapa(resultado_str)
            partes_respuesta.append(
                types.Part.from_function_response(name=nombre, response={'result': resultado_str})
            )
        contents.append(types.Content(role="user", parts=partes_respuesta))

    # Se agotaron las rondas: se pide la respuesta final sin más herramientas
    _estado("✍️ Redactando respuesta…")
    final = generar(contents, types.GenerateContentConfig(system_instruction=system_prompt, temperature=temp))
    return final.text if final else "Error al redactar respuesta."


# --- CHAT INPUT CON GUARDRAIL ---
if prompt := (st.chat_input("Pregunta por una guía (ej. CCL-1020) o consulta políticas...")
               or st.session_state.pop("prompt_pendiente", None)):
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
                    st.session_state.mapa_guias = []
                    st.session_state.mapa_abierto = False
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

# --- MAPA (persiste hasta que el usuario lo cierre) ---
mostrar_mapa()

from fastmcp import FastMCP
import psycopg2
from psycopg2 import pool
import os
import logging
import threading
import joblib
from contextlib import contextmanager
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(level=logging.INFO)
log = logging.getLogger("ServidorCCL")

mcp = FastMCP("ServidorCCL")

# ---------------------------------------------------------------------------
# Recursos compartidos (se crean una sola vez, no en cada llamada)
# ---------------------------------------------------------------------------
RUTA_MODELO = Path(__file__).parent / "modelo_retrasos.pkl"
_modelo = None
_modelo_lock = threading.Lock()

_pool = None
_pool_lock = threading.Lock()


def get_modelo():
    """Carga el modelo ML una sola vez (cacheado en memoria)."""
    global _modelo
    if _modelo is None:
        with _modelo_lock:
            if _modelo is None:
                log.info("Cargando modelo ML...")
                _modelo = joblib.load(RUTA_MODELO)
                log.info("Modelo ML cargado.")
    return _modelo


def get_pool():
    """Pool de conexiones a Supabase, creado la primera vez que se necesita."""
    global _pool
    if _pool is None:
        with _pool_lock:
            if _pool is None:
                db_url = os.getenv("SUPABASE_DB_URL")
                if not db_url:
                    raise RuntimeError("SUPABASE_DB_URL no está configurada.")
                _pool = pool.ThreadedConnectionPool(
                    minconn=1, maxconn=5, dsn=db_url, connect_timeout=10
                )
    return _pool


@contextmanager
def db_cursor(commit: bool = False):
    """Entrega un cursor desde el pool y siempre devuelve la conexión."""
    p = get_pool()
    conn = p.getconn()
    try:
        with conn.cursor() as cur:
            yield cur
        if commit:
            conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        p.putconn(conn)


# --- HERRAMIENTA 1: Consultar Guías ---
@mcp.tool()
def consultar_estado_guia(numero_guia: str) -> str:
    """Consulta el estado de una guía de envío de CCL usando su número de guía."""
    numero_guia = (numero_guia or "").strip()
    if not numero_guia:
        return "Error: debes indicar un número de guía."

    try:
        with db_cursor() as cur:
            cur.execute(
                """SELECT numero_guia, destinatario, estado, ubicacion_actual,
                          fecha_estimada, lat, lng, distancia_km,
                          trafico_alto, clima_lluvioso
                   FROM guias_envio WHERE numero_guia = %s""",
                (numero_guia,),
            )
            row = cur.fetchone()

        if not row:
            return "No se encontró la guía."

        estado = row[2] or "desconocido"
        alerta = (
            " [ALERTA DE RETRASO. Sugiere contactar al cliente.]"
            if estado.lower() == "retrasado"
            else ""
        )
        # Se incluyen los datos de ML para que el agente pueda predecir si lo necesita
        return (
            f"Guía {row[0]}: Destinatario {row[1]} - Estado: {estado}. "
            f"Ubicación: {row[3]}. Entrega: {row[4]}. Lat: {row[5]} Lng: {row[6]}. "
            f"Datos para predicción -> Distancia: {row[7]}km, Tráfico: {row[8]}, "
            f"Lluvia: {row[9]}.{alerta}"
        )
    except Exception as e:
        log.exception("Error consultando guía")
        return f"Error técnico al consultar la guía: {e}"


# --- HERRAMIENTA 2: Guardar Habilidad (Hermes) ---
@mcp.tool()
def guardar_habilidad(contexto: str, solucion: str) -> str:
    """Guarda una estrategia de resolución de problemas en la memoria a largo plazo (Hermes Style)."""
    contexto, solucion = (contexto or "").strip(), (solucion or "").strip()
    if not contexto or not solucion:
        return "Error: contexto y solución no pueden estar vacíos."

    try:
        with db_cursor(commit=True) as cur:
            cur.execute(
                "INSERT INTO habilidades_agente (contexto, solucion) VALUES (%s, %s)",
                (contexto, solucion),
            )
        return "✅ Habilidad guardada en la memoria a largo plazo exitosamente."
    except Exception as e:
        log.exception("Error guardando habilidad")
        return f"Error guardando habilidad: {e}"


# --- HERRAMIENTA 3: Consultar Habilidades (Hermes) ---
@mcp.tool()
def consultar_habilidades() -> str:
    """Consulta las habilidades y aprendizajes previos del agente en la memoria a largo plazo."""
    try:
        with db_cursor() as cur:
            cur.execute(
                "SELECT contexto, solucion FROM habilidades_agente "
                "ORDER BY fecha_creacion DESC LIMIT 5"
            )
            rows = cur.fetchall()

        if not rows:
            return "No hay habilidades guardadas aún. Aprenderé de esta interacción."

        lineas = ["MEMORIA A LARGO PLAZO (HABILIDADES APRENDIDAS):"]
        lineas += [f"- Contexto: {r[0]} | Solución aplicada: {r[1]}" for r in rows]
        return "\n".join(lineas)
    except Exception as e:
        log.exception("Error consultando habilidades")
        return f"Error consultando habilidades: {e}"


# --- HERRAMIENTA 4: Predicción de Retrasos con Machine Learning ---
@mcp.tool()
def predecir_retraso(distancia_km: float, trafico_alto: int, clima_lluvioso: int) -> str:
    """
    Predice la probabilidad de que una guía se retrase usando un modelo de Machine Learning.
    Los parámetros deben ser: distancia_km (número), trafico_alto (1 si hay tráfico, 0 si no), clima_lluvioso (1 si llueve, 0 si no).
    """
    if distancia_km < 0:
        return "Error: la distancia no puede ser negativa."
    if trafico_alto not in (0, 1) or clima_lluvioso not in (0, 1):
        return "Error: trafico_alto y clima_lluvioso deben ser 0 o 1."

    try:
        modelo = get_modelo()  # ya cacheado, no se recarga del disco
        probabilidad = modelo.predict_proba(
            [[distancia_km, trafico_alto, clima_lluvioso]]
        )[0][1]

        if probabilidad > 0.7:
            return f"🔴 ALTA probabilidad de retraso ({probabilidad*100:.1f}%). Se recomienda notificar al cliente."
        elif probabilidad > 0.4:
            return f"🟡 PROBABILIDAD MEDIA de retraso ({probabilidad*100:.1f}%). Monitorear la guía."
        return f"🟢 BAJA probabilidad de retraso ({probabilidad*100:.1f}%). La guía llegará a tiempo."
    except Exception as e:
        log.exception("Error en el modelo de ML")
        return f"Error en el modelo de ML: {e}"


if __name__ == "__main__":
    mcp.run()

from fastmcp import FastMCP
import psycopg2
import os
import sys
from dotenv import load_dotenv

load_dotenv()

mcp = FastMCP("ServidorCCL")

# --- HERRAMIENTA 1: Consultar Guías (La que ya teníamos) ---
@mcp.tool()
def consultar_estado_guia(numero_guia: str) -> str:
    """Consulta el estado de una guía de envío de CCL usando su número de guía."""
    db_url = os.getenv("SUPABASE_DB_URL")
    if not db_url: return "Error: DB URL no configurada."

    try:
        conn = psycopg2.connect(db_url)
        cur = conn.cursor()
        cur.execute(
            "SELECT numero_guia, destinatario, estado, ubicacion_actual, fecha_estimada, lat, lng FROM guias_envio WHERE numero_guia = %s",
            (numero_guia,)
        )
        row = cur.fetchone()
        cur.close()
        conn.close()
        
        if row:
            estado = row[2]
            alerta = " [ALERTA DE RETRASO. Sugiere contactar al cliente.]" if estado.lower() == "retrasado" else ""
            return f"Guía {row[0]}: Destinatario {row[1]} - Estado: {estado}. Ubicación: {row[3]}. Entrega: {row[4]}. Lat: {row[5]} Lng: {row[6]}.{alerta}"
        return "No se encontró la guía."
    except Exception as e:
        return f"Error técnico: {e}"

# --- HERRAMIENTA 2: Guardar Habilidad (Simulación Hermes) ---
@mcp.tool()
def guardar_habilidad(contexto: str, solucion: str) -> str:
    """Guarda una estrategia de resolución de problemas en la memoria a largo plazo (Hermes Style)."""
    db_url = os.getenv("SUPABASE_DB_URL")
    try:
        conn = psycopg2.connect(db_url)
        cur = conn.cursor()
        cur.execute(
            "INSERT INTO habilidades_agente (contexto, solucion) VALUES (%s, %s)",
            (contexto, solucion)
        )
        conn.commit()
        cur.close()
        conn.close()
        return "✅ Habilidad guardada en la memoria a largo plazo exitosamente."
    except Exception as e:
        return f"Error guardando habilidad: {e}"

# --- HERRAMIENTA 3: Consultar Habilidades (Simulación Hermes) ---
@mcp.tool()
def consultar_habilidades() -> str:
    """Consulta las habilidades y aprendizajes previos del agente en la memoria a largo plazo."""
    db_url = os.getenv("SUPABASE_DB_URL")
    try:
        conn = psycopg2.connect(db_url)
        cur = conn.cursor()
        cur.execute("SELECT contexto, solucion FROM habilidades_agente ORDER BY fecha_creacion DESC LIMIT 5")
        rows = cur.fetchall()
        cur.close()
        conn.close()
        
        if not rows:
            return "No hay habilidades guardadas aún. Aprenderé de esta interacción."
        
        memoria = "MEMORIA A LARGO PLAZO (HABILIDADES APRENDIDAS):\n"
        for r in rows:
            memoria += f"- Contexto: {r[0]} | Solución aplicada: {r[1]}\n"
        return memoria
    except Exception as e:
        return f"Error consultando habilidades: {e}"

if __name__ == "__main__":
    mcp.run()
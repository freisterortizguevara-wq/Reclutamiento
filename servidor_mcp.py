from fastmcp import FastMCP
import psycopg2
import os
import sys
import json
from dotenv import load_dotenv

# Cargar variables (en local desde .env, en Render desde el entorno)
load_dotenv()

mcp = FastMCP("ServidorCCL")

@mcp.tool()
def consultar_estado_guia(numero_guia: str) -> str:
    """Consulta el estado de una guía de envío de CCL usando su número de guía."""
    db_url = os.getenv("SUPABASE_DB_URL")
    
    if not db_url:
        return "Error interno: No se encontró la URL de la base de datos."

    try:
        conn = psycopg2.connect(db_url)
        cur = conn.cursor()
        
        # Consulta directa a PostgreSQL
        cur.execute(
            "SELECT numero_guia, destinatario, estado, ubicacion_actual, fecha_estimada, lat, lng FROM guias_envio WHERE numero_guia = %s",
            (numero_guia,)
        )
        row = cur.fetchone()
        
        cur.close()
        conn.close()
        
        if row:
            return f"Guía {row[0]}: Destinatario {row[1]} - Estado: {row[2]}. Ubicación: {row[3]}. Entrega: {row[4]}. Lat: {row[5]} Lng: {row[6]}"
        else:
            return "No se encontró ninguna guía con ese número en el sistema de CCL."
            
    except Exception as e:
        print(f"Error en DB: {e}", file=sys.stderr)
        return f"Error técnico al consultar la base de datos."

if __name__ == "__main__":
    mcp.run()
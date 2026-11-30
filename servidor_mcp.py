from fastmcp import FastMCP
from supabase import create_client, Client
import os
import sys
from dotenv import load_dotenv
from pathlib import Path

# Forzar la búsqueda del .env en la misma carpeta del script
env_path = Path(__file__).parent / '.env'
load_dotenv(dotenv_path=env_path)

url = os.getenv("SUPABASE_URL")
key = os.getenv("SUPABASE_KEY")

if not url or not key:
    print(f"❌ ERROR: Faltan SUPABASE_URL o SUPABASE_KEY en el entorno o en {env_path}", file=sys.stderr)
    sys.exit(1)

try:
    supabase: Client = create_client(url, key)
except Exception as e:
    print(f"❌ ERROR creando cliente Supabase: {e}", file=sys.stderr)
    sys.exit(1)

mcp = FastMCP("ServidorCCL")

@mcp.tool()
def consultar_estado_guia(numero_guia: str) -> str:
    """Consulta el estado de una guía de envío de CCL usando su número de guía."""
    try:
        response = supabase.table("guias_envio").select("*").eq("numero_guia", numero_guia).execute()
        
        if response.data and len(response.data) > 0:
            guia = response.data[0]
            # Incluimos Lat y Lng para el mapa
            return f"Guía {guia['numero_guia']}: Destinatario {guia['destinatario']} - Estado: {guia['estado']}. Ubicación: {guia['ubicacion_actual']}. Entrega: {guia['fecha_estimada']}. Lat: {guia.get('lat')} Lng: {guia.get('lng')}"
        else:
            return "No se encontró ninguna guía con ese número."
    except Exception as e:
        return f"Error: {str(e)}"

if __name__ == "__main__":
    print("✅ Servidor MCP de CCL iniciando...", file=sys.stderr)
    mcp.run()
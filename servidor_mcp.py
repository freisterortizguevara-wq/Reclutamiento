from fastmcp import FastMCP
from supabase import create_client, Client
import os
from dotenv import load_dotenv

load_dotenv()

# Configurar Supabase (lee las variables de entorno)
url = os.getenv("SUPABASE_URL")
key = os.getenv("SUPABASE_KEY")
supabase: Client = create_client(url, key)

mcp = FastMCP("ServidorActivosReal")

@mcp.tool()
def consultar_estado_candidato(cedula: str) -> str:
    """Consulta el estado de contratación de un candidato usando su número de cédula en la base de datos de Activos."""
    try:
        # Hacemos la consulta real a Supabase (PostgreSQL)
        response = supabase.table("candidatos").select("*").eq("cedula", cedula).execute()
        
        if response.data and len(response.data) > 0:
            candidato = response.data[0]
            # Formateamos la respuesta como un texto natural para el agente
            detalle = f"Detalle: {candidato.get('detalle')}. " if candidato.get('detalle') else ""
            fecha = f"Fecha de entrevista: {candidato.get('fecha_entrevista')}" if candidato.get('fecha_entrevista') else ""
            return f"Candidato: {candidato['nombre']} - Estado: {candidato['estado']}. {detalle}{fecha}"
        else:
            return "No se encontró ningún candidato con esa cédula."
    except Exception as e:
        return f"Error consultando la base de datos: {str(e)}"

if __name__ == "__main__":
    mcp.run()
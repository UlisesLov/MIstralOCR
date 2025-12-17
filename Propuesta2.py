import argparse
import json
import os
import sys
import time
import hashlib
import base64
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

try:
    import requests
    import pytesseract
    from pdf2image import convert_from_path
    import pandas as pd
except ImportError as e:
    print(f"Error: {e}")
    print("Instala: pip install requests pdf2image pillow pandas openpyxl pytesseract")
    sys.exit(1)

class RateLimitException(Exception):
    """Excepción específica para rate limits"""
    pass

class MistralOCRProcessor:
    def __init__(self, use_mistral=True, mistral_api_key=None, cache_dir="cache"):
        self.use_mistral = use_mistral
        self.mistral_api_key = mistral_api_key
        self.request_delay = 5
        self.cache_dir = cache_dir
        self.rate_limit_hit = False
        self.failed_pages = []
        self.max_retries = 3
        
        # Inicializar cliente de Mistral si está disponible
        if use_mistral and mistral_api_key:
            try:
                from mistralai import Mistral
                self.client = Mistral(api_key=mistral_api_key)
                self.model = "mistral-large-latest"
                print("Cliente Mistral inicializado")
            except ImportError:
                print("ADVERTENCIA: No se encontró mistralai. Instala con: pip install mistralai")
                print("Usando solo Tesseract")
                self.use_mistral = False
                self.client = None
        else:
            self.client = None
            self.model = None
        
        self.stats = {
            'procesadas': 0,
            'desde_cache': 0,
            'errores': 0,
            'reintentos': 0
        }
        
        # Inicializar caché
        if cache_dir:
            self.cache_path = Path(cache_dir)
            self.cache_path.mkdir(exist_ok=True)
        else:
            self.cache_path = None
    
    def get_cache_key(self, image_path: str) -> str:
        """Genera clave única para caché"""
        try:
            with open(image_path, 'rb') as f:
                file_content = f.read()
                return hashlib.md5(file_content).hexdigest()
        except:
            return hashlib.md5(f"{image_path}_{os.path.getsize(image_path)}".encode()).hexdigest()
    
    def get_from_cache(self, cache_key: str) -> Optional[Dict]:
        """Obtiene datos del caché"""
        if not self.cache_path:
            return None
            
        cache_file = self.cache_path / f"{cache_key}.json"
        if cache_file.exists():
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.stats['desde_cache'] += 1
                    print(f"✓ Caché encontrada")
                    return data
            except:
                pass
        return None
    
    def save_to_cache(self, cache_key: str, data: Dict):
        """Guarda datos en caché"""
        if not self.cache_path:
            return
            
        cache_file = self.cache_path / f"{cache_key}.json"
        try:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
        except:
            pass
    
    def encode_image_optimized(self, image_path: str) -> str:
        """Codifica imagen optimizando tamaño"""
        try:
            with Image.open(image_path) as img:
                # Redimensionar si es muy grande
                max_size = (1200, 1200)
                if img.width > max_size[0] or img.height > max_size[1]:
                    img.thumbnail(max_size, Image.Resampling.LANCZOS)
                
                # Convertir a RGB si es necesario
                if img.mode not in ('RGB', 'L'):
                    img = img.convert('RGB')
                
                # Guardar en buffer
                from io import BytesIO
                buffer = BytesIO()
                img.save(buffer, format='PNG', optimize=True)
                buffer.seek(0)
                
                return base64.b64encode(buffer.read()).decode('utf-8')
        except Exception as e:
            print(f"Error codificando imagen: {e}")
            # Fallback
            with open(image_path, 'rb') as f:
                return base64.b64encode(f.read()).decode('utf-8')
    
    def extract_with_mistral(self, image_base64: str, page_num: int) -> Optional[Dict]:
        """Extrae texto de imagen usando Mistral AI"""
        if not self.client or not self.model:
            return None
        
                        # Prompt optimizado para formularios con titulos de casillas
        prompt = """Analiza esta imagen de formulario y extrae la informacion en formato JSON.

El formulario contiene:

1. DATOS PERSONALES:
   - Nombre completo
   - Edad (numero)
   - Sexo (Hombre, Mujer, Prefiero no decir)
   - Municipio

2. CASILLAS DE PROPUESTAS (A, B, C):
   Cada casilla tiene una estructura que incluye:
   - TITULO DE LA CASILLA (texto principal en la parte superior de la casilla)
   - Tres campos que deben completarse:
     * ¿Donde? (ubicacion especifica)
     * ¿Que? (accion o proyecto especifico)
     * ¿Por que? (justificacion o motivo)

IMPORTANTE: Presta atencion a que cada casilla (A, B, C) tiene su propio TITULO o PROGRAMA que aparece claramente en la imagen. Por ejemplo:
   - Casilla A podria decir "Programa de reforzamiento"
   - Casilla B podria decir "Programa de Proyeccion agropecuaria"  
   - Casilla C podria decir "Incentivo gubernamental" con subtitulo "Creacion de viviendas"

INSTRUCCIONES CRITICAS:
1. Responde SOLO con JSON valido
2. NO incluyas texto adicional, explicaciones, ni formato markdown
3. Usa null para campos vacios o no legibles
4. Si una casilla no tiene informacion en sus campos (donde, que, por_que), no la incluyas en el array
5. Sigue EXACTAMENTE este formato:

{
  "datos_personales": {
    "nombre": "texto completo del nombre",
    "edad": numero o null,
    "sexo": "Hombre/Mujer/Prefiero no decir",
    "municipio": "texto completo del municipio"
  },
  "casillas": [
    {
      "casilla": "A",
      "titulo_casilla": "texto completo del titulo/programa de la casilla A",
      "donde": "texto completo del campo ¿Donde?",
      "que": "texto completo del campo ¿Que?",
      "por_que": "texto completo del campo ¿Por que?"
    },
    {
      "casilla": "B", 
      "titulo_casilla": "texto completo del titulo/programa de la casilla B",
      "donde": "texto completo del campo ¿Donde?",
      "que": "texto completo del campo ¿Que?",
      "por_que": "texto completo del campo ¿Por que?"
    },
    {
      "casilla": "C",
      "titulo_casilla": "texto completo del titulo/programa de la casilla C (incluye subtitulos si existen)",
      "donde": "texto completo del campo ¿Donde?",
      "que": "texto completo del campo ¿Que?",
      "por_que": "texto completo del campo ¿Por que?"
    }
  ]
}

PUNTOS CLAVE PARA LA EXTRACCION:
- Extrae el TITULO de cada casilla TAL CUAL aparece en la imagen
- Si una casilla tiene texto en varias lineas (como "Incentivo gubernamental" y "Creacion de viviendas"), combinalas en un solo string
- Los campos "donde", "que", "por_que" corresponden a los tres espacios que deben llenarse en cada casilla
- Si una casilla esta completamente vacia (sin titulo ni campos), omitela del array
- Conserva TODO el texto encontrado, no resumas ni parafrasees
- Si el formulario tiene menos de 3 casillas, incluye solo las que encuentres

Si no hay casillas con informacion, deja "casillas" como un array vacio []."""


        for attempt in range(self.max_retries):
            try:
                print(f"  Enviando a Mistral AI (intento {attempt + 1})...")
                
                # Llamar a la API
                response = self.client.chat.complete(
                    model=self.model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {"type": "image_url", "image_url": f"data:image/png;base64,{image_base64}"}
                            ]
                        }
                    ],
                    temperature=0.1,
                    max_tokens=10000
                )
                
                # Extraer respuesta
                content = response.choices[0].message.content.strip()
                
                # Limpiar JSON
                if content.startswith('```json'):
                    content = content[7:]
                elif content.startswith('```'):
                    content = content[3:]
                
                if content.endswith('```'):
                    content = content[:-3]
                
                content = content.strip()
                
                # Parsear JSON
                try:
                    datos = json.loads(content)
                    
                    # Agregar metadata
                    datos['metadata'] = {
                        'pagina': page_num,
                        'procesado_con': 'mistral-ai',
                        'timestamp': datetime.now().isoformat(),
                        'modelo': self.model,
                        'intento': attempt + 1
                    }
                    
                    print(f"  ✓ Página {page_num} procesada con Mistral")
                    return datos
                    
                except json.JSONDecodeError as e:
                    print(f"  Error parseando JSON: {e}")
                    if attempt < self.max_retries - 1:
                        time.sleep(3)
                        continue
                    return None
                    
            except Exception as e:
                print(f"  Error API Mistral: {type(e).__name__}")
                if attempt < self.max_retries - 1:
                    time.sleep(5)
                    continue
                return None
        
        return None
    
    def _process_with_tesseract(self, image_path: str, page_num: int) -> Dict:
        """Procesamiento con Tesseract OCR"""
        try:
            image = Image.open(image_path)
            text = pytesseract.image_to_string(image, lang='spa')
            
            # Estructura básica
            datos = {
                'datos_personales': {
                    'nombre': None,
                    'edad': None,
                    'sexo': None,
                    'municipio': None
                },
                'casillas': [],
                'metadata': {
                    'pagina': page_num,
                    'procesado_con': 'tesseract',
                    'timestamp': datetime.now().isoformat()
                },
                'texto_completo': text[:1000]  # Guardar primer pedazo
            }
            
            print(f"  ✓ Página {page_num} procesada con Tesseract")
            return datos
            
        except Exception as e:
            print(f"  Error Tesseract: {e}")
            return {
                'datos_personales': {},
                'casillas': [],
                'metadata': {'pagina': page_num, 'error': str(e)},
                'error': True
            }
    
    def process_single_image(self, image_path: str, page_num: int) -> Dict:
        """Procesa una sola imagen"""
        print(f"\nProcesando página {page_num}...")
        
        # Verificar caché
        cache_key = self.get_cache_key(image_path)
        cached_data = self.get_from_cache(cache_key)
        
        if cached_data:
            self.stats['procesadas'] += 1
            return cached_data
        
        datos = None
        
        # Intentar con Mistral si está disponible
        if self.use_mistral and self.client and not self.rate_limit_hit:
            image_base64 = self.encode_image_optimized(image_path)
            datos = self.extract_with_mistral(image_base64, page_num)
        
        # Fallback a Tesseract
        if not datos:
            datos = self._process_with_tesseract(image_path, page_num)
            datos['metadata']['fallback'] = True
        
        # Guardar en caché si se procesó
        if datos and 'error' not in datos:
            self.save_to_cache(cache_key, datos)
        
        self.stats['procesadas'] += 1
        return datos
    
    def process_pdf(self, pdf_path: str, output_dir: str = "output", 
                   start_page: int = 1, end_page: Optional[int] = None,
                   page_spec: Optional[str] = None) -> List[Dict]:
        """Procesa PDF completo"""
        
        # Crear directorio de salida
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Convertir PDF a imágenes
        print(f"Convirtiendo PDF a imágenes...")
        try:
            images = convert_from_path(pdf_path, dpi=200)
        except Exception as e:
            print(f"Error convirtiendo PDF: {e}")
            return []
        
        total_pages = len(images)
        
        # Determinar páginas a procesar
        if page_spec:
            # Procesar páginas específicas
            page_numbers = self.parse_page_specification(page_spec, total_pages)
        else:
            if end_page is None:
                end_page = total_pages
            page_numbers = list(range(start_page, min(end_page, total_pages) + 1))
        
        print(f"{total_pages} páginas encontradas")
        print(f"Procesando {len(page_numbers)} páginas")
        
        resultados = []
        
        for idx, page_num in enumerate(page_numbers, 1):
            print(f"\n{'='*50}")
            print(f"Página {page_num}/{total_pages} ({idx}/{len(page_numbers)})")
            
            # Guardar imagen temporal
            temp_image = output_path / f"temp_page_{page_num}.png"
            try:
                images[page_num - 1].save(temp_image, 'PNG')
            except:
                print(f"Error guardando imagen de página {page_num}")
                self.failed_pages.append(page_num)
                continue
            
            # Procesar imagen
            datos = self.process_single_image(str(temp_image), page_num)
            
            if datos:
                # Guardar JSON
                json_file = output_path / f"pagina_{page_num:03d}.json"
                with open(json_file, 'w', encoding='utf-8') as f:
                    json.dump(datos, f, ensure_ascii=False, indent=2)
                
                resultados.append(datos)
                print(f"Guardado: {json_file.name}")
            else:
                print(f"Falló el procesamiento de la página {page_num}")
                self.failed_pages.append(page_num)
                self.stats['errores'] += 1
            
            # Limpiar imagen temporal
            try:
                temp_image.unlink()
            except:
                pass
            
            # Delay entre requests
            if idx < len(page_numbers) and self.use_mistral:
                time.sleep(self.request_delay)
        
        self._generate_summary(resultados, output_dir)
        return resultados
    
    def parse_page_specification(self, page_spec: str, total_pages: int) -> List[int]:
        """Parsea especificación de páginas"""
        pages = []
        
        if not page_spec:
            return list(range(1, total_pages + 1))
        
        parts = page_spec.replace(' ', '').split(',')
        
        for part in parts:
            if '-' in part:
                try:
                    start_str, end_str = part.split('-', 1)
                    start = max(1, int(start_str))
                    end = min(int(end_str), total_pages)
                    pages.extend(range(start, end + 1))
                except:
                    continue
            else:
                try:
                    page = int(part)
                    if 1 <= page <= total_pages:
                        pages.append(page)
                except:
                    continue
        
        return sorted(set(pages))
    
    def export_to_excel(self, json_dir: str, excel_path: str):
        """Exporta a Excel"""
        json_files = sorted(Path(json_dir).glob("pagina_*.json"))
        
        if not json_files:
            print("No hay archivos JSON para exportar")
            return
        
        filas = []
        
        for json_file in json_files:
            with open(json_file, 'r', encoding='utf-8') as f:
                datos = json.load(f)
            
            # Extraer datos personales
            datos_personales = datos.get('datos_personales', {})
            
            fila = {
                'Página': datos.get('metadata', {}).get('pagina', ''),
                'Procesado con': datos.get('metadata', {}).get('procesado_con', ''),
                'Nombre': datos_personales.get('nombre', ''),
                'Edad': datos_personales.get('edad', ''),
                'Sexo': datos_personales.get('sexo', ''),
                'Municipio': datos_personales.get('municipio', ''),
            }
            
            # Agregar casillas
            casillas = datos.get('casillas', [])
            for casilla in casillas:
                letra = casilla.get('casilla', '')
                fila[f'Casilla {letra} - Donde'] = casilla.get('donde', '')
                fila[f'Casilla {letra} - Que'] = casilla.get('que', '')
                fila[f'Casilla {letra} - Por que'] = casilla.get('por_que', '')
            
            filas.append(fila)
        
        df = pd.DataFrame(filas)
        df.to_excel(excel_path, index=False, engine='openpyxl')
        print(f"Excel generado: {excel_path} ({len(filas)} registros)")
    
    def _generate_summary(self, resultados: List[Dict], output_dir: str):
        """Genera resumen"""
        summary = {
            "total_paginas": len(resultados),
            "exitosas": len([r for r in resultados if r]),
            "fallidas": len(self.failed_pages),
            "paginas_fallidas": self.failed_pages,
            "estadisticas_cache": self.stats,
            "timestamp": datetime.now().isoformat()
        }
        
        summary_file = Path(output_dir) / "_resumen.json"
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        self.print_summary()
    
    def print_summary(self):
        """Imprime resumen"""
        print("\n" + "="*50)
        print("RESUMEN DEL PROCESAMIENTO")
        print("="*50)
        print(f"Páginas procesadas: {self.stats['procesadas']}")
        print(f"Desde caché: {self.stats['desde_cache']}")
        print(f"Errores: {self.stats['errores']}")
        
        if self.failed_pages:
            print(f"\nPáginas con errores: {self.failed_pages}")
            print(f"Para reprocesar: --pages '{','.join(map(str, self.failed_pages))}'")
        
        print("="*50)

def verificar_api_key(api_key: Optional[str]) -> bool:
    """Verifica API key"""
    return bool(api_key and len(api_key) > 20)

def main():
    parser = argparse.ArgumentParser(description='Procesador de formularios con OCR')
    
    parser.add_argument('archivo', help='Archivo PDF a procesar')
    parser.add_argument('--api-key', help='API Key de Mistral')
    parser.add_argument('--output', '-o', default='output', help='Directorio de salida')
    parser.add_argument('--excel', '-e', help='Generar archivo Excel')
    parser.add_argument('--solo-tesseract', action='store_true', help='Usar solo Tesseract')
    parser.add_argument('--pages', type=str, help='Páginas específicas (ej: "1,3,5-10")')
    parser.add_argument('--start-page', type=int, default=1, help='Página inicial')
    parser.add_argument('--end-page', type=int, help='Página final')
    parser.add_argument('--cache-dir', default='cache', help='Directorio de caché')
    parser.add_argument('--delay', type=int, default=2, help='Delay entre requests')
    
    args = parser.parse_args()
    
    # Validar archivo
    if not os.path.exists(args.archivo):
        print(f"Error: Archivo no encontrado: {args.archivo}")
        return
    
    # Configurar procesador
    use_mistral = not args.solo_tesseract and verificar_api_key(args.api_key)
    
    processor = MistralOCRProcessor(
        use_mistral=use_mistral,
        mistral_api_key=args.api_key,
        cache_dir=args.cache_dir
    )
    processor.request_delay = args.delay
    
    print("\n" + "="*60)
    print("PROCESADOR DE FORMULARIOS")
    print("="*60)
    print(f"Archivo: {args.archivo}")
    print(f"Modo: {'Mistral + Tesseract' if use_mistral else 'Solo Tesseract'}")
    print(f"Salida: {args.output}")
    print("="*60 + "\n")
    
    try:
        # Procesar PDF
        resultados = processor.process_pdf(
            args.archivo,
            args.output,
            start_page=args.start_page,
            end_page=args.end_page,
            page_spec=args.pages
        )
        
        # Exportar a Excel si se solicita
        if args.excel:
            processor.export_to_excel(args.output, args.excel)
        
        print("\n✓ Proceso completado")
        
    except KeyboardInterrupt:
        print("\n\n✗ Proceso interrumpido")
        processor.print_summary()
    except Exception as e:
        print(f"\n✗ Error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()

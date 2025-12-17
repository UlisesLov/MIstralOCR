import argparse
import json
import os
import sys
import time
import hashlib
import base64
from pathlib import Path
from datetime import datetime
from typing import Optional, List, Dict, Tuple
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

class SemillerosMistralProcessor:
    def __init__(self, use_mistral=True, mistral_api_key=None, cache_dir="cache"):
        self.use_mistral = use_mistral
        self.mistral_api_key = mistral_api_key
        self.request_delay = 5
        self.cache_dir = cache_dir
        self.rate_limit_hit = False
        self.failed_pages = []
        self.stats = {
            'procesadas': 0,
            'desde_cache': 0,
            'errores': 0,
            'reintentos': 0
        }
        
        # Inicializar caché correctamente
        if cache_dir:
            self.cache_path = Path(cache_dir)
            self.cache_path.mkdir(exist_ok=True)
            print(f"Directorio de caché: {self.cache_path.absolute()}")
        else:
            self.cache_path = None
    
    def get_cache_key(self, image_path: str) -> str:
        """Genera clave única para caché basada en contenido de imagen"""
        try:
            with open(image_path, 'rb') as f:
                file_content = f.read()
                return hashlib.md5(file_content).hexdigest()
        except Exception as e:
            print(f"Error al generar clave de caché: {e}")
            # Fallback: usar nombre del archivo y tamaño
            return hashlib.md5(f"{image_path}_{os.path.getsize(image_path)}".encode()).hexdigest()
    
    def get_from_cache(self, cache_key: str) -> Optional[Dict]:
        """Obtiene datos del caché si existen"""
        if not self.cache_path:
            return None
            
        cache_file = self.cache_path / f"{cache_key}.json"
        print(f"Buscando en caché: {cache_file.name}")
        
        if cache_file.exists():
            try:
                with open(cache_file, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.stats['desde_cache'] += 1
                    print(f"Caché encontrada para {cache_file.name}")
                    return data
            except Exception as e:
                print(f"Error leyendo caché {cache_file}: {e}")
                return None
        else:
            print(f"Caché NO encontrada: {cache_file.name}")
        return None
    
    def save_to_cache(self, cache_key: str, data: Dict):
        """Guarda datos en caché"""
        if not self.cache_path:
            return
            
        cache_file = self.cache_path / f"{cache_key}.json"
        try:
            with open(cache_file, 'w', encoding='utf-8') as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
            print(f"Caché guardada: {cache_file.name}")
        except Exception as e:
            print(f"No se pudo guardar en caché: {e}")
    
    def encode_image_optimized(self, image_path: str) -> str:
        """Codifica imagen optimizando tamaño para la API"""
        try:
            with Image.open(image_path) as img:
                # Redimensionar si es muy grande (API limits)
                max_size = (1600, 1600)  # Reducido para evitar timeouts
                
                # Verificar si la imagen es demasiado grande
                if img.width > max_size[0] or img.height > max_size[1]:
                    print(f"Imagen muy grande ({img.width}x{img.height}), redimensionando...")
                    img.thumbnail(max_size, Image.Resampling.LANCZOS)
                    print(f"Redimensionada a {img.width}x{img.height}")
                
                # Convertir a RGB si es necesario
                if img.mode not in ('RGB', 'L'):
                    img = img.convert('RGB')
                
                # Mejorar contraste para OCR si es imagen escaneada
                if self._looks_like_scanned_document(img):
                    print(f"Mejorando contraste de imagen escaneada...")
                    img = self._enhance_image_for_ocr(img)
                
                # Guardar temporalmente en formato optimizado
                from io import BytesIO
                buffer = BytesIO()
                
                # Reducir calidad para imágenes grandes
                quality = 85 if max(img.width, img.height) > 1000 else 95
                img.save(buffer, format='PNG', optimize=True, quality=quality)
                buffer.seek(0)
                
                image_size_kb = len(buffer.getvalue()) / 1024
                print(f"Tamaño de imagen: {image_size_kb:.1f} KB")
                
                return base64.b64encode(buffer.read()).decode('utf-8')
        except Exception as e:
            print(f"Error al codificar imagen: {e}")
            # Fallback: leer archivo directamente con tamaño reducido
            try:
                with Image.open(image_path) as img:
                    img.thumbnail((1200, 1200), Image.Resampling.LANCZOS)
                    buffer = BytesIO()
                    img.save(buffer, format='PNG', optimize=True)
                    buffer.seek(0)
                    return base64.b64encode(buffer.read()).decode('utf-8')
            except:
                # Último fallback
                with open(image_path, 'rb') as f:
                    return base64.b64encode(f.read()).decode('utf-8')
    
    def _looks_like_scanned_document(self, img: Image.Image) -> bool:
        """Determina si la imagen parece ser un documento escaneado"""
        # Verificar si es en escala de grises
        if img.mode == 'L':
            return True
        
        # Verificar si tiene bajo contraste (posible escaneo)
        from PIL import ImageStat
        stat = ImageStat.Stat(img)
        
        if len(stat.mean) >= 3:
            # Calcular rango de brillo
            brightness_range = max(stat.mean) - min(stat.mean)
            return brightness_range < 100  # Bajo contraste
        
        return False
    
    def _enhance_image_for_ocr(self, img: Image.Image) -> Image.Image:
        """Mejora la imagen para OCR"""
        try:
            from PIL import ImageEnhance, ImageFilter
            
            # Convertir a escala de grises si no lo está
            if img.mode != 'L':
                img = img.convert('L')
            
            # Mejorar contraste
            enhancer = ImageEnhance.Contrast(img)
            img = enhancer.enhance(2.0)  # Aumentar contraste
            
            # Mejorar nitidez
            enhancer = ImageEnhance.Sharpness(img)
            img = enhancer.enhance(1.5)
            
            # Aplicar filtro para reducir ruido
            img = img.filter(ImageFilter.MedianFilter(size=3))
            
            return img
        except Exception as e:
            print(f"Error mejorando imagen: {e}")
            return img
    
    def process_with_mistral(self, image_path: str, max_retries: int = 5) -> Optional[Dict]:
        """Procesa imagen con Mistral API con reintentos inteligentes - MEJORADO"""
        
        for attempt in range(max_retries):
            try:
                # Codificar imagen
                image_base64 = self.encode_image_optimized(image_path)
                
                # Preparar request
                headers = {
                    "Authorization": f"Bearer {self.mistral_api_key}",
                    "Content-Type": "application/json"
                }

                # CORRECCIÓN: Usar modelo pixtral-12b-2409 para imágenes
                # Siempre usamos pixtral porque procesamos imágenes
                model = "pixtral-12b-2409"  # Modelo multimodal para imágenes
                
                # TEXTO MEJORADO PARA EVITAR JSON INCOMPLETOS
                prompt_text = """Analiza este formulario de proyecto y extrae EXACTAMENTE esta información en formato JSON:

{
  "datos_generales": {
    "nombre": "nombre completo del estudiante",
    "edad": número,
    "sexo": "Hombre/Mujer/Prefiero no contestar",
    "centro_educativo": "nombre del centro",
    "municipio": "nombre del municipio",
    "localidad": "nombre de la localidad"
  },
  "proyecto": {
    "nombre_proyecto": "nombre del proyecto",
    "sector": "sector seleccionado",
    "alcance": "Nacional/Regional/Estatal/Municipal/Local",
    "descripcion": "descripción COMPLETA del proyecto, extrae TODO el texto visible"
  }
}

IMPORTANTE CRÍTICO:
1. Responde SOLO con el JSON completo y válido
2. El JSON DEBE cerrar todas las llaves correctamente
3. Si un campo está vacío, usa "" (cadena vacía)
4. Para "edad": usa solo números o null
5. Para "sexo": solo "Hombre", "Mujer" o "Prefiero no contestar"
6. Asegúrate de que el JSON termine con }} (dos llaves de cierre)
7. NO dejes el JSON incompleto
8. Si el texto es muy largo en "descripcion", acórtalo pero mantén el sentido
9. Si no puedes leer algo, usa "" en lugar de dejarlo incompleto

Devuelve ÚNICAMENTE el JSON válido, sin explicaciones, sin markdown, sin texto adicional."""

                payload = {
                    "model": model,
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {
                                    "type": "text",
                                    "text": prompt_text
                                },
                                {
                                    "type": "image_url",
                                    "image_url": f"data:image/png;base64,{image_base64}"
                                }
                            ]
                        }
                    ],
                    "temperature": 0.1,
                    "max_tokens": 10000  # Más tokens para descripciones largas
                }
                
                # Hacer request con timeout progresivo
                timeout = 60 + (attempt * 30)  # Aumenta con cada reintento
                
                response = requests.post(
                    "https://api.mistral.ai/v1/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=timeout
                )
                
                # Manejar respuestas
                if response.status_code == 200:
                    result = response.json()
                    content = result['choices'][0]['message']['content']
                    
                    # Limpiar y parsear JSON con manejo robusto
                    content = self._clean_json_response(content)
                    
                    # Intentar parsear el JSON
                    datos = self._safe_json_parse(content)
                    
                    if datos:
                        # Convertir estructura anidada a plana (compatibilidad)
                        flat_data = self._flatten_structure(datos)
                        flat_data = self._normalize_data(flat_data)
                        
                        return flat_data
                    else:
                        print(f"JSON inválido, reintentando...")
                        continue
                
                elif response.status_code == 503:
                    wait_time = 10 * (attempt + 1)
                    print(f"Servidor saturado (503). Esperando {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                
                elif response.status_code == 429:
                    wait_time = 30 * (attempt + 1)
                    print(f"Rate limit (429). Esperando {wait_time}s...")
                    time.sleep(wait_time)
                    continue
                
                elif response.status_code == 402:
                    print(f"Créditos insuficientes (402) - Cambiando a Tesseract")
                    raise RateLimitException("Insufficient credits")
                
                elif response.status_code == 400:
                    print(f"Error 400: Imagen muy grande o formato inválido")
                    # Intentar con imagen más pequeña
                    if attempt < max_retries - 1:
                        print(f"Reintentando con imagen más pequeña...")
                        time.sleep(5)
                        continue
                    return None
                
                else:
                    print(f"Error HTTP {response.status_code}: {response.text[:200]}")
                    if attempt < max_retries - 1:
                        time.sleep(5 * (attempt + 1))
                        continue
                    return None
                    
            except requests.exceptions.Timeout:
                print(f"Timeout (intento {attempt + 1}/{max_retries})")
                if attempt < max_retries - 1:
                    time.sleep(10)
                    continue
                return None
            
            except requests.exceptions.ConnectionError:
                print(f"Error de conexión (intento {attempt + 1}/{max_retries})")
                if attempt < max_retries - 1:
                    time.sleep(15)
                    continue
                return None
            
            except json.JSONDecodeError as e:
                print(f"Error parseando JSON: {e}")
                print(f"Contenido recibido (primeros 500 chars): {content[:500] if 'content' in locals() else 'No content'}")
                
                # Intentar reparar JSON incompleto
                if 'content' in locals():
                    datos_reparados = self._repair_incomplete_json(content)
                    if datos_reparados:
                        print(f"JSON reparado exitosamente")
                        flat_data = self._flatten_structure(datos_reparados)
                        flat_data = self._normalize_data(flat_data)
                        return flat_data
                
                if attempt < max_retries - 1:
                    print(f"Reintentando... ({attempt + 1}/{max_retries})")
                    time.sleep(3)
                    continue
                return None
            
            except RateLimitException:
                raise
            
            except Exception as e:
                print(f"Error inesperado: {type(e).__name__}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(5)
                    continue
                return None
        
        return None
    
    def _clean_json_response(self, content: str) -> str:
        """Limpia la respuesta JSON de la API"""
        content = content.strip()
        
        # Remover markdown code blocks
        if content.startswith('```json'):
            content = content[7:]
        elif content.startswith('```'):
            content = content[3:]
        
        if content.endswith('```'):
            content = content[:-3]
        
        content = content.strip()
        
        # Remover texto antes o después del JSON
        json_start = content.find('{')
        json_end = content.rfind('}') + 1
        
        if json_start != -1 and json_end != 0:
            content = content[json_start:json_end]
        
        return content
    
    def _safe_json_parse(self, content: str) -> Optional[Dict]:
        """Parseo seguro de JSON con múltiples intentos"""
        if not content or content.strip() == '':
            return None
        
        # Intentar parseo directo
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            pass
        
        # Intentar agregar llaves de cierre faltantes
        if content.count('{') > content.count('}'):
            content += '}' * (content.count('{') - content.count('}'))
        
        # Intentar parsear de nuevo
        try:
            return json.loads(content)
        except json.JSONDecodeError:
            return None
    
    def _repair_incomplete_json(self, content: str) -> Optional[Dict]:
        """Intenta reparar JSON incompleto o truncado"""
        try:
            # Buscar el inicio del JSON
            start_idx = content.find('{')
            if start_idx == -1:
                return None
            
            # Buscar posibles finales
            end_candidates = []
            for i in range(len(content)-1, start_idx-1, -1):
                if content[i] == '}':
                    # Verificar si hay un par correspondiente
                    partial = content[start_idx:i+1]
                    if partial.count('{') == partial.count('}'):
                        end_candidates.append(i)
            
            if not end_candidates:
                return None
            
            # Tomar el final más largo posible
            end_idx = max(end_candidates)
            json_str = content[start_idx:end_idx+1]
            
            # Intentar parsear
            return json.loads(json_str)
            
        except Exception as e:
            print(f"No se pudo reparar JSON: {e}")
            return None
    
    def _flatten_structure(self, datos: Dict) -> Dict:
        """Convierte estructura anidada a plana para compatibilidad"""
        flat = {}
        
        # Datos generales
        if 'datos_generales' in datos:
            for key, value in datos['datos_generales'].items():
                flat[key] = value
        
        # Proyecto
        if 'proyecto' in datos:
            proyecto = datos['proyecto']
            if 'nombre_proyecto' in proyecto:
                flat['nombre_proyecto'] = proyecto['nombre_proyecto']
            if 'sector' in proyecto:
                flat['sector'] = proyecto['sector']
            if 'alcance' in proyecto:
                flat['alcance'] = proyecto['alcance']
            if 'descripcion' in proyecto:
                flat['descripcion'] = proyecto['descripcion']
        
        return flat
    
    def _normalize_data(self, datos: Dict) -> Dict:
        """Normaliza datos extraídos"""
        if 'edad' in datos and datos['edad']:
            try:
                if isinstance(datos['edad'], str):
                    datos['edad'] = int(datos['edad'].strip())
                else:
                    datos['edad'] = int(datos['edad'])
            except (ValueError, TypeError):
                datos['edad'] = None
        
        if 'sexo' in datos and datos['sexo']:
            sexo_map = {
                'M': 'Hombre', 'MASCULINO': 'Hombre', 'HOMBRE': 'Hombre',
                'F': 'Mujer', 'FEMENINO': 'Mujer', 'MUJER': 'Mujer',
                'Prefiero no contestar': None
            }
            sexo_str = str(datos['sexo']).upper().strip()
            datos['sexo'] = sexo_map.get(sexo_str, datos['sexo'])
        
        for key, value in datos.items():
            if isinstance(value, str) and not value.strip():
                datos[key] = None
        
        return datos
    
    def process_single_image(self, image_path, page_num=1):
        """Procesa una sola imagen con caché MEJORADO"""
        print(f"\nProcesando página {page_num}...")
        
        # Verificar caché primero
        cache_key = self.get_cache_key(image_path)
        print(f"Clave de caché: {cache_key[:16]}...")
        
        cached_data = self.get_from_cache(cache_key)
        
        if cached_data:
            print(f"Usando caché para página {page_num}")
            self.stats['procesadas'] += 1
            return cached_data
        
        datos = None
        max_attempts = 3
        
        for attempt in range(max_attempts):
            try:
                if self.use_mistral and self.mistral_api_key and not self.rate_limit_hit:
                    print(f"Intentando con Mistral API (intento {attempt + 1}/{max_attempts})...")
                    datos = self.process_with_mistral(image_path)
                    if datos:
                        datos['procesado_con'] = 'mistral'
                        datos['pagina'] = page_num
                        print(f"Mistral procesó exitosamente la página {page_num}")
                        break
                    else:
                        print(f"Mistral devolvió datos vacíos, intentando Tesseract...")
                        datos = self._process_with_tesseract(image_path, page_num)
                        if datos:
                            break
                else:
                    print(f"Usando Tesseract OCR...")
                    datos = self._process_with_tesseract(image_path, page_num)
                    if datos:
                        break
                    
            except RateLimitException:
                print(f"Rate limit alcanzado, usando Tesseract")
                self.rate_limit_hit = True
                datos = self._process_with_tesseract(image_path, page_num)
                if datos:
                    break
                    
            except Exception as e:
                print(f"Error en intento {attempt + 1}: {e}")
                if attempt < max_attempts - 1:
                    print(f"Reintentando en 3 segundos...")
                    time.sleep(3)
                else:
                    print(f"Todos los intentos fallaron para página {page_num}")
                    datos = self._process_with_tesseract(image_path, page_num)
        
        if datos:
            # Guardar en caché solo si se procesó correctamente
            self.save_to_cache(cache_key, datos)
            self.stats['procesadas'] += 1
            print(f"Página {page_num} procesada exitosamente")
        else:
            print(f"Falló el procesamiento de la página {page_num}")
            self.failed_pages.append(page_num)
            self.stats['errores'] += 1
        
        return datos
    
    def _process_with_tesseract(self, image_path, page_num=1):
        """Fallback a Tesseract con extracción mejorada"""
        try:
            image = Image.open(image_path)
            
            custom_config = r'--oem 3 --psm 6'
            text = pytesseract.image_to_string(image, lang='spa', config=custom_config)
            
            if text.strip():
                extracted = self._extract_fields_from_text(text)
                extracted['texto_extraido_completo'] = text
                extracted['procesado_con'] = 'tesseract'
                extracted['pagina'] = page_num
                
                print(f"Texto extraído ({len(text)} caracteres)")
                return extracted
            else:
                print(f"No se extrajo texto")
                return None
                
        except Exception as e:
            print(f"Error Tesseract: {e}")
            return None
    
    def _extract_fields_from_text(self, text: str) -> Dict:
        """Extrae campos del texto OCR usando patrones MEJORADOS"""
        import re
        
        datos = {
            "nombre": None,
            "edad": None,
            "sexo": None,
            "centro_educativo": None,
            "municipio": None,
            "localidad": None,
            "nombre_proyecto": None,
            "sector": None,
            "alcance": None,
            "descripcion": None
        }
        
        text_lower = text.lower()
        
        # MUNICIPIO
        municipio_patterns = [
            r'municipio[:\s]+([a-záéíóúñ\s]+?)(?:\n|localidad|$)',
            r'municipio[:\s]*\n\s*([a-záéíóúñ\s]+)',
            r'(?:^|\n)municipio[:\s]*([a-záéíóúñ\s]{3,50})',
        ]
        for pattern in municipio_patterns:
            match = re.search(pattern, text_lower, re.IGNORECASE | re.MULTILINE)
            if match:
                datos['municipio'] = match.group(1).strip().title()
                break
        
        # LOCALIDAD
        localidad_patterns = [
            r'localidad[:\s]+([a-záéíóúñ\s]+?)(?:\n|nombre|proyecto|$)',
            r'localidad[:\s]*\n\s*([a-záéíóúñ\s]+)',
            r'(?:colonia|comunidad)[:\s]+([a-záéíóúñ\s]+)',
        ]
        for pattern in localidad_patterns:
            match = re.search(pattern, text_lower, re.IGNORECASE | re.MULTILINE)
            if match:
                datos['localidad'] = match.group(1).strip().title()
                break
        
        # NOMBRE DEL PROYECTO
        proyecto_patterns = [
            r'nombre\s+del?\s+proyecto[:\s]*\n?\s*([^\n]{10,150})',
            r'proyecto[:\s]*\n?\s*([^\n]{10,150})',
            r'título[:\s]*\n?\s*([^\n]{10,150})',
        ]
        for pattern in proyecto_patterns:
            match = re.search(pattern, text_lower, re.IGNORECASE | re.MULTILINE)
            if match:
                datos['nombre_proyecto'] = match.group(1).strip()
                datos['nombre_proyecto'] = re.sub(r'\s+', ' ', datos['nombre_proyecto'])
                break
        
        # SECTOR
        sector_patterns = [
            r'sector[:\s]+([a-záéíóúñ\s]+?)(?:\n|alcance|descripción|$)',
            r'área[:\s]+([a-záéíóúñ\s]+?)(?:\n|$)',
            r'(?:campo|medio ambiente|movilidad|salud|educación|seguridad|tecnología)',
        ]
        for pattern in sector_patterns:
            match = re.search(pattern, text_lower, re.IGNORECASE)
            if match:
                if len(match.groups()) > 0:
                    datos['sector'] = match.group(1).strip().title()
                else:
                    datos['sector'] = match.group(0).strip().title()
                break
        
        # DESCRIPCIÓN
        descripcion_patterns = [
            r'descripci[óo]n[:\s]+([^\n]+(?:\n(?!nombre|edad|sexo|municipio|localidad|sector)[^\n]+)*)',
            r'descripci[óo]n[:\s]*\n\s*([^]+?)(?:\n\s*\n|\n[A-Z][a-z]+:|$)',
            r'(?:describe|explica)[:\s]+([^\n]+(?:\n[^\n]+)*)',
        ]
        
        for pattern in descripcion_patterns:
            match = re.search(pattern, text_lower, re.IGNORECASE | re.MULTILINE | re.DOTALL)
            if match:
                desc_text = match.group(1).strip()
                desc_text = re.sub(r' +', ' ', desc_text)
                desc_text = re.sub(r'\n\s*\n', '\n\n', desc_text)
                if len(desc_text) > 20:
                    datos['descripcion'] = desc_text
                    break
        
        if not datos['descripcion']:
            paragraphs = [p.strip() for p in text.split('\n\n') if len(p.strip()) > 50]
            if paragraphs:
                datos['descripcion'] = max(paragraphs, key=len)
        
        # EDAD
        edad_match = re.search(r'edad[:\s]*(\d{1,2})', text_lower)
        if edad_match:
            try:
                datos['edad'] = int(edad_match.group(1))
            except:
                pass
        
        # SEXO
        sexo_match = re.search(r'sexo[:\s]*(hombre|mujer|masculino|femenino|m|f)', text_lower, re.IGNORECASE)
        if sexo_match:
            value = sexo_match.group(1).upper()
            if value in ['M', 'MASCULINO', 'HOMBRE']:
                datos['sexo'] = 'Hombre'
            elif value in ['F', 'FEMENINO', 'MUJER']:
                datos['sexo'] = 'Mujer'
        
        # ALCANCE
        alcance_match = re.search(r'alcance[:\s]*(nacional|regional|estatal|municipal|local)', text_lower, re.IGNORECASE)
        if alcance_match:
            datos['alcance'] = alcance_match.group(1).capitalize()
        
        # CENTRO EDUCATIVO
        centro_patterns = [
            r'(?:escuela|centro educativo|institución)[:\s]+([^\n]{5,80})',
            r'(?:secundaria|primaria|preparatoria)[:\s]+([^\n]{5,80})',
        ]
        for pattern in centro_patterns:
            match = re.search(pattern, text_lower, re.IGNORECASE)
            if match:
                datos['centro_educativo'] = match.group(1).strip().title()
                break
        
        # NOMBRE
        nombre_patterns = [
            r'(?:^|\n)\s*([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+){1,4})\s*(?:\n|$)',
            r'nombre\s*(?:completo)?[:\s]+([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)+)',
            r'^([A-ZÁÉÍÓÚÑ][a-záéíóúñ]+\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+(?:\s+[A-ZÁÉÍÓÚÑ][a-záéíóúñ]+)*)'
        ]
        
        for pattern in nombre_patterns:
            nombre_match = re.search(pattern, text, re.MULTILINE | re.IGNORECASE)
            if nombre_match:
                nombre_candidate = nombre_match.group(1).strip()
                palabras_excluir = ['nombre', 'proyecto', 'formulario', 'semillero', 'datos', 'informacion', 
                                   'estudiante', 'escuela', 'centro', 'descripcion', 'sector']
                if (not any(word in nombre_candidate.lower() for word in palabras_excluir) 
                    and len(nombre_candidate) > 5
                    and ' ' in nombre_candidate):
                    datos['nombre'] = nombre_candidate
                    break
        
        return datos

    def parse_page_specification(self, page_spec: str, total_pages: int) -> List[int]:
        """
        Parsea una especificación de páginas en formato:
        "1,3,5,10-15,20" -> [1, 3, 5, 10, 11, 12, 13, 14, 15, 20]
        """
        pages = []
        
        if not page_spec or page_spec.strip() == "":
            return list(range(1, total_pages + 1))
        
        parts = page_spec.replace(' ', '').split(',')
        
        for part in parts:
            if '-' in part:
                # Es un rango
                try:
                    start_str, end_str = part.split('-', 1)
                    start = int(start_str)
                    end = int(end_str)
                    
                    # Validar que estén dentro del rango válido
                    start = max(1, min(start, total_pages))
                    end = max(1, min(end, total_pages))
                    
                    if start <= end:
                        pages.extend(range(start, end + 1))
                    else:
                        # Rango inverso
                        pages.extend(range(end, start + 1))
                except ValueError:
                    print(f"Advertencia: Rango inválido '{part}', ignorando...")
            else:
                # Es una página individual
                try:
                    page = int(part)
                    if 1 <= page <= total_pages:
                        pages.append(page)
                    else:
                        print(f"Advertencia: Página {page} fuera de rango (1-{total_pages}), ignorando...")
                except ValueError:
                    print(f"Advertencia: Valor inválido '{part}', ignorando...")
        
        # Eliminar duplicados y ordenar
        unique_pages = sorted(set(pages))
        return unique_pages

    def process_specific_pages(self, pdf_path: str, output_dir: str, page_numbers: List[int]) -> List[Dict]:
        """
        Procesa páginas específicas de un PDF
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        print(f"Convirtiendo PDF a imágenes...")
        try:
            images = convert_from_path(pdf_path, dpi=300)
        except Exception as e:
            print(f"Error convirtiendo PDF: {e}")
            return []
        
        total_pages = len(images)
        
        # Filtrar páginas válidas
        valid_pages = [p for p in page_numbers if 1 <= p <= total_pages]
        
        if not valid_pages:
            print(f"No hay páginas válidas para procesar")
            return []
        
        print(f"{total_pages} páginas encontradas en el PDF")
        print(f"Procesando {len(valid_pages)} páginas específicas: {valid_pages}")
        
        resultados = []
        
        # Obtener offset para numeración continua
        offset = self.get_last_page_number(output_dir)
        
        for i, page_num in enumerate(valid_pages, 1):
            print(f"\n{'='*60}")
            print(f"Página {page_num} ({i}/{len(valid_pages)})")
            print('='*60)
            
            # Verificar que la página existe
            if page_num > total_pages:
                print(f"Error: Página {page_num} no existe en el PDF (máx: {total_pages})")
                continue
            
            # Guardar imagen temporal
            temp_image = output_path / f"temp_page_{page_num}.png"
            images[page_num - 1].save(temp_image, 'PNG')
            
            # Procesar
            datos = self.process_single_image(str(temp_image), page_num)
            
            if datos:
                # Agregar metadata
                datos['metadata'] = {
                    'pagina': page_num,
                    'archivo': pdf_path,
                    'fecha_procesamiento': datetime.now().isoformat()
                }

                numero_final = offset + i
                json_file = output_path / f"pagina_{numero_final:03d}.json"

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
                temp_image.unlink(missing_ok=True)
            except:
                pass
            
            # Pausa entre requests para evitar rate limits
            if i < len(valid_pages) and self.use_mistral and not self.rate_limit_hit:
                print(f"Esperando {self.request_delay}s...")
                time.sleep(self.request_delay)
            
            if self.rate_limit_hit:
                print(f"\nLÍMITE DE API DETECTADO")
                print(f"Cambiando a modo Tesseract para páginas restantes...")
                self.use_mistral = False
        
        self._generate_summary(resultados, output_dir)
        return resultados

    def process_pdf(self, pdf_path, output_dir="output_mistral", start_page=1, end_page=None, page_spec=None):
        """Procesa PDF completo con recuperación - MEJORADO"""
        
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        print(f"Convirtiendo PDF a imágenes...")
        try:
            images = convert_from_path(pdf_path, dpi=300)
        except Exception as e:
            print(f"Error convirtiendo PDF: {e}")
            return []
        
        total_pages = len(images)
        
        # Determinar qué páginas procesar
        if page_spec:
            # Usar especificación de páginas específicas
            page_numbers = self.parse_page_specification(page_spec, total_pages)
            return self.process_specific_pages(pdf_path, output_dir, page_numbers)
        else:
            # Usar rango tradicional
            if end_page is None:
                end_page = total_pages
            
            print(f"{total_pages} páginas encontradas")
            print(f"Procesando páginas {start_page} a {end_page}")
            
            resultados = []
            
            # Obtener offset para numeración continua
            offset = self.get_last_page_number(output_dir)
            
            for i in range(start_page - 1, min(end_page, total_pages)):
                page_num = i + 1
                
                print(f"\n{'='*60}")
                print(f"Página {page_num}/{total_pages}")
                print('='*60)
                
                # Guardar imagen temporal
                temp_image = output_path / f"temp_page_{page_num}.png"
                images[i].save(temp_image, 'PNG')
                
                # Procesar
                datos = self.process_single_image(str(temp_image), page_num)
                
                if datos:
                    # Agregar metadata
                    datos['metadata'] = {
                        'pagina': page_num,
                        'archivo': pdf_path,
                        'fecha_procesamiento': datetime.now().isoformat()
                    }

                    numero_final = offset + page_num
                    json_file = output_path / f"pagina_{numero_final:03d}.json"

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
                    temp_image.unlink(missing_ok=True)
                except:
                    pass
                
                # Pausa entre requests para evitar rate limits
                if page_num < end_page and self.use_mistral and not self.rate_limit_hit:
                    print(f"Esperando {self.request_delay}s...")
                    time.sleep(self.request_delay)
                
                if self.rate_limit_hit:
                    print(f"\nLÍMITE DE API DETECTADO")
                    print(f"Cambiando a modo Tesseract para páginas restantes...")
                    self.use_mistral = False
            
            self._generate_summary(resultados, output_dir)
            return resultados

    def get_last_page_number(self, output_dir: str) -> int:
        """Obtiene el último número de página ya guardado en la carpeta."""
        output_path = Path(output_dir)
        json_files = list(output_path.glob("pagina_*.json"))

        if not json_files:
            return 0

        numeros = []
        for file in json_files:
            try:
                num = int(file.stem.split("_")[1])
                numeros.append(num)
            except:
                pass

        return max(numeros) if numeros else 0

    def export_to_excel(self, json_dir: str, excel_path: str):
        """Exporta todos los JSONs a Excel"""
        
        json_files = sorted(Path(json_dir).glob("pagina_*.json"))
        
        if not json_files:
            print("No hay archivos JSON para exportar")
            return
        
        filas = []
        
        for json_file in json_files:
            with open(json_file, 'r', encoding='utf-8') as f:
                datos = json.load(f)
            
            fila = {
                'Página': datos.get('metadata', {}).get('pagina', ''),
                'Procesado con': datos.get('procesado_con', ''),
                'Nombre': datos.get('nombre', ''),
                'Edad': datos.get('edad', ''),
                'Sexo': datos.get('sexo', ''),
                'Centro Educativo': datos.get('centro_educativo', ''),
                'Municipio': datos.get('municipio', ''),
                'Localidad': datos.get('localidad', ''),
                'Nombre del Proyecto': datos.get('nombre_proyecto', ''),
                'Sector': datos.get('sector', ''),
                'Alcance': datos.get('alcance', ''),
                'Descripción': datos.get('descripcion', ''),
            }
            filas.append(fila)
        
        df = pd.DataFrame(filas)
        df.to_excel(excel_path, index=False, engine='openpyxl')
        print(f"Excel generado: {excel_path} ({len(filas)} páginas)")

    def validate_extracted_data(self, datos: Dict) -> bool:
        """Valida datos extraídos con ÉNFASIS en campos críticos"""
        is_valid = True
        
        validations = {
            "edad": lambda x: x is None or (isinstance(x, int) and 5 <= x <= 25),
            "sexo": lambda x: x in ["Hombre", "Mujer", None],
            "alcance": lambda x: x is None or x.capitalize() in ["Nacional", "Regional", "Estatal", "Municipal", "Local"]
        }
        
        for field, validator in validations.items():
            if field in datos and not validator(datos[field]):
                print(f"'{field}' = {datos[field]} (sospechoso)")
                is_valid = False
        
        campos_criticos = {
            'nombre_proyecto': 10,
            'descripcion': 20,
            'municipio': 3,
            'localidad': 3,
            'sector': 3
        }
        
        print(f"\nValidación de campos críticos:")
        for campo, min_length in campos_criticos.items():
            if campo in datos:
                valor = datos[campo]
                if valor and len(str(valor)) >= min_length:
                    print(f"   {campo}: {len(str(valor))} caracteres")
                elif valor:
                    print(f"   {campo}: {len(str(valor))} caracteres (corto)")
                else:
                    print(f"   {campo}: vacío")
        
        return is_valid

    def _generate_summary(self, resultados: List, output_dir: str):
        """Genera resumen con estadísticas MEJORADO"""
        exitosos = [r for r in resultados if r]
        
        mistral_count = len([r for r in exitosos if r.get('procesado_con') != 'tesseract'])
        tesseract_count = len([r for r in exitosos if r.get('procesado_con') == 'tesseract'])
        
        summary = {
            "total_paginas": len(resultados),
            "exitosas": len(exitosos),
            "fallidas": len(resultados) - len(exitosos),
            "tasa_exito": f"{(len(exitosos)/len(resultados)*100):.1f}%" if resultados else "0%",
            "metodos_usados": {
                "mistral": mistral_count,
                "tesseract": tesseract_count
            },
            "estadisticas": {
                "con_nombre": len([r for r in exitosos if r.get('nombre')]),
                "con_edad": len([r for r in exitosos if r.get('edad')]),
                "con_proyecto": len([r for r in exitosos if r.get('nombre_proyecto')]),
                "con_descripcion": len([r for r in exitosos if r.get('descripcion')]),
                "con_municipio": len([r for r in exitosos if r.get('municipio')]),
                "con_localidad": len([r for r in exitosos if r.get('localidad')]),
                "con_sector": len([r for r in exitosos if r.get('sector')])
            },
            "calidad_descripciones": {
                "completas_100_chars": len([r for r in exitosos if r.get('descripcion') and len(r.get('descripcion', '')) >= 100]),
                "medianas_50_chars": len([r for r in exitosos if r.get('descripcion') and 50 <= len(r.get('descripcion', '')) < 100]),
                "cortas_menos_50": len([r for r in exitosos if r.get('descripcion') and len(r.get('descripcion', '')) < 50])
            },
            "cache_estadisticas": self.stats
        }
        
        summary_file = os.path.join(output_dir, "_resumen.json")
        with open(summary_file, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        
        self.print_summary()
        
        print(f"\nTiempo total: {time.time() - getattr(self, 'start_time', time.time()):.1f} segundos")

    def print_summary(self):
        """Imprime resumen del procesamiento"""
        print("\n" + "="*60)
        print("RESUMEN DEL PROCESAMIENTO")
        print("="*60)
        print(f"Páginas procesadas: {self.stats['procesadas']}")
        print(f"Desde caché: {self.stats['desde_cache']}")
        print(f"Nuevas procesadas: {self.stats['procesadas'] - self.stats['desde_cache']}")
        print(f"Errores: {self.stats['errores']}")
        
        if self.failed_pages:
            print(f"\nPáginas con errores: {', '.join(map(str, self.failed_pages))}")
            print(f"Puedes reprocesarlas con: --pages {','.join(map(str, self.failed_pages))}")
        
        print("="*60)

def verificar_api_key(api_key: Optional[str]) -> bool:
    """Verifica API key"""
    if not api_key:
        return False
    if len(api_key) < 20:
        return False
    return True

def main():
    parser = argparse.ArgumentParser(
        description='Sistema OCR robusto con Mistral API - VERSIÓN MEJORADA',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Ejemplos:

  # Con Mistral (intentará primero, fallback a Tesseract)
  python OCR.py Semillero.pdf --api-key TU_KEY
  
  # Solo Tesseract
  python OCR.py Semillero.pdf --solo-tesseract
  
  # Con exportación a Excel
  python OCR.py Semillero.pdf --api-key TU_KEY --excel resultados.xlsx
  
  # Procesar páginas específicas (ej: 1, 3, 5-10, 15)
  python OCR.py Semillero.pdf --api-key TU_KEY --pages "1,3,5-10,15"
  
  # Procesar rango de páginas
  python OCR.py Semillero.pdf --api-key TU_KEY --start-page 5 --end-page 10
  
  # Procesar páginas que fallaron anteriormente
  python OCR.py Semillero.pdf --api-key TU_KEY --pages "14,27,42"
        """
    )
    
    parser.add_argument('archivo', help='Archivo PDF a procesar')
    parser.add_argument('--api-key', help='API Key de Mistral', default=None)
    parser.add_argument('--output', '-o', default='output', 
                       help='Directorio de salida')
    parser.add_argument('--excel', '-e', help='Generar archivo Excel')
    parser.add_argument('--solo-tesseract', action='store_true', 
                       help='Usar solo Tesseract')
    parser.add_argument('--no-cache', action='store_true',
                       help='Desactivar caché')
    parser.add_argument('--delay', type=int, default=5,
                       help='Delay entre requests (segundos)')
    parser.add_argument('--start-page', type=int, default=1, help='Página inicial (si no se usa --pages)')
    parser.add_argument('--end-page', type=int, help='Página final (si no se usa --pages)')
    parser.add_argument('--pages', type=str, help='Páginas específicas a procesar (ej: "1,3,5-10,15")')
    parser.add_argument('--cache-dir', default='cache', help='Directorio de caché')
    
    args = parser.parse_args()
    
    if not os.path.exists(args.archivo):
        print(f"Archivo no encontrado: {args.archivo}")
        return
    
    if not args.archivo.lower().endswith('.pdf'):
        print("Solo se soportan archivos PDF")
        return
    
    use_mistral = not args.solo_tesseract and bool(args.api_key)
    
    if use_mistral:
        if verificar_api_key(args.api_key):
            print("API Key válida")
        else:
            print("API Key inválida, usando solo Tesseract")
            use_mistral = False
    
    cache_dir = None if args.no_cache else args.cache_dir
    
    processor = SemillerosMistralProcessor(
        use_mistral=use_mistral,
        mistral_api_key=args.api_key,
        cache_dir=cache_dir
    )
    processor.request_delay = args.delay
    processor.start_time = time.time()
    
    print("\n" + "="*70)
    print("PROCESADOR DE FORMULARIOS SEMILLEROS - VERSIÓN MEJORADA")
    print("="*70)
    print(f"Archivo: {args.archivo}")
    print(f"Modo: {'Mistral + Tesseract (fallback)' if use_mistral else 'Solo Tesseract'}")
    print(f"Caché: {'Activado' if cache_dir else 'Desactivado'}")
    if cache_dir:
        print(f"Directorio de caché: {cache_dir}")
    print(f"Salida: {args.output}")
    print(f"Delay: {args.delay}s")
    
    if args.pages:
        print(f"Páginas específicas: {args.pages}")
    else:
        print(f"Páginas: {args.start_page} a {args.end_page if args.end_page else 'final'}")
    
    print("="*70 + "\n")
    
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
        
        print("\nProceso completado")
        
    except KeyboardInterrupt:
        print("\n\nProceso interrumpido por el usuario")
        processor.print_summary()
        print(f"\nPuedes continuar con: --pages {','.join(map(str, processor.failed_pages)) if processor.failed_pages else '1'}")
        sys.exit(0)
    
    except Exception as e:
        print(f"\nError fatal: {e}")
        processor.print_summary()
        sys.exit(1)

if __name__ == "__main__":
    main()
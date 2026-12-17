# Control de diapositivas con gestos

Aplicación local con una CNN MobileNetV3 Small y MediaPipe para recortar la mano. Los gestos acordados son:

| Gesto | Acción |
|---|---|
| Palma abierta | Siguiente diapositiva (flecha derecha) |
| Puño cerrado | Diapositiva anterior (flecha izquierda) |
| Dos dedos en V | Iniciar presentación (F5) |
| Pulgar arriba | Finalizar presentación (Esc, mantener 2 segundos) |

## Entrenar con ejemplos de esta cámara

Los recortes de Zenodo se regeneran con `python -m gesture_slides.prepare_zenodo --config config.yaml`. Descarga/prepara las cuatro clases complementarias y crea los recortes RGB con:

```powershell
python -m gesture_slides.prepare_supplement --config config.yaml
python -m gesture_slides.prepare_crops --config config.yaml
```

El complemento trae 50 imágenes por pose, con licencia MIT. Se usa como apoyo; se combinan sus fotos con las capturas de webcam para las clases V y pulgar arriba.

Para adaptar el modelo a otra cámara o persona, añade capturas locales. Ejecuta:

```powershell
python -m gesture_slides.capture_gestures --config config.yaml
```

En la ventana, selecciona la etiqueta con `1` palma, `2` puño, `3` V o `4` pulgar arriba. Coloca la mano como indica la etiqueta y pulsa `C` para capturar. Se guardan hasta 16 recortes por gesto y sesión. Repite cada gesto en al menos cuatro sesiones; pulsa `N` para iniciar una sesión nueva y variar un poco posición, distancia e iluminación. Pulsa `Q` al terminar. Solo se guardan recortes de la mano, no video.

Después entrena y evalúa:

```powershell
python -m gesture_slides.train --config config.yaml
python -m gesture_slides.inspect_data --config config.yaml
python -m pytest -q
```

El entrenamiento equilibra el peso de las clases, separa sesiones completas entre entrenamiento, validación y prueba, usa CUDA cuando está disponible y guarda métricas, matriz de confusión e historial de épocas en `models/`.

### Resultado del entrenamiento actual

La corrida guardada en `models/` entrenó en una NVIDIA RTX 5070 Laptop con CUDA y seleccionó la época 9. En el conjunto de prueba reservado por sesiones (158 recortes), obtuvo 98,7 % de exactitud, 96,9 % de exactitud balanceada y F1 macro de 0,980. Reconoció correctamente las 52 imágenes de puño, las 74 de palma y las 16 de V; para pulgar arriba acertó 14 de 16 y confundió dos con palma abierta. Es una evaluación interna con las capturas y fuentes de este proyecto, no una garantía para cualquier cámara o iluminación.

## Probar

Primero activa el entorno desde la carpeta del proyecto:

```powershell
.\.venv\Scripts\Activate.ps1
```

Prueba reconocimiento sin mandar teclas:

```powershell
python -m gesture_slides.realtime --config config.yaml --preview-only
```

Cuando reconozca bien los cuatro gestos, cierra la vista previa con `Q`. Abre la presentación y ejecuta el modo activo:

```powershell
python -m gesture_slides.realtime --config config.yaml
```

Si la presentación no está corriendo, muestra la V para enviar F5. Haz clic en la ventana de la presentación para que reciba las flechas y los demás comandos. El pulgar arriba envía Esc tras sostenerlo dos segundos. Termina el proceso con `Q` en la ventana de la cámara o `Ctrl+C` en la terminal. La integración se comprobó en PowerPoint: la V inició la presentación con F5, palma y puño enviaron avanzar y retroceder, y pulgar arriba la cerró con Esc. PowerPoint volvió al editor en la diapositiva actual.

## Dataset de base

El proyecto conserva [Zenodo: Hand gestures raw images](https://doi.org/10.5281/zenodo.3271625), con licencia CC BY 4.0, y usa imágenes complementarias de [Shima Azizi Majd](https://github.com/shimaazizi/HandGesture-Recognizer) (MIT). El repositorio complementario declara que su propio modelo alcanzó 50 % en su test; ese valor no es una métrica del modelo de este proyecto. Las capturas locales ayudan a adaptar V y pulgar arriba a la webcam usada.

## Instalación

Python 3.12:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
pip install -e .
```

# Dataset y capturas

## Dataset base y complemento

El proyecto conserva [Hand gestures raw images de Zenodo](https://doi.org/10.5281/zenodo.3271625), con licencia CC BY 4.0. Sus clases `fist` y `open_hand` aportan ejemplos para retroceder y avanzar. Las carpetas `left_hand` y `right_hand` no se usan porque esos gestos dejaron de formar parte del clasificador.

Los recortes procesados están en `data/processed/crops/<clase>/`. MediaPipe detecta y recorta la mano tanto al preparar el dataset como durante la cámara en vivo.

Se añaden 50 imágenes por gesto del [repositorio HandGesture-Recognizer de Shima Azizi Majd](https://github.com/shimaazizi/HandGesture-Recognizer), que incluye Open Palm, Fist, Peace Sign y Thumbs Up bajo licencia MIT. El README de origen informa 50 % de exactitud de su propio clasificador; esa cifra no se atribuye al modelo de este proyecto y se utiliza solo como conjunto complementario.

```powershell
python -m gesture_slides.prepare_supplement --config config.yaml
python -m gesture_slides.prepare_crops --config config.yaml
```

## Gestos personalizados

Zenodo no contiene la pose V ni el pulgar arriba. Se capturan en esta PC con:

```powershell
python -m gesture_slides.capture_gestures --config config.yaml
```

Seleccionar 1 palma, 2 puño, 3 V o 4 pulgar arriba; pulsar `C` para guardar recortes, `N` para iniciar otra sesión y `Q` para salir. El código limita a 16 recortes por clase y sesión. Capturar al menos cuatro sesiones por gesto, con cambios pequeños de encuadre e iluminación. Las imágenes se almacenan solo al elegir explícitamente la clase e iniciar captura; no se guarda video.

## Separación y evaluación

El entrenamiento conserva cada grupo `user_sNN` completo en un solo split, así fotogramas casi iguales no se dispersan entre entrenamiento, validación y prueba. Los archivos duplicados idénticos se cuentan una sola vez y cada clase recibe peso balanceado durante el ajuste. Revisa `models/split_manifest.json`, `models/test_metrics.json`, `models/training_history.csv` y `models/training_results.png` después de entrenar.

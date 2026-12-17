# Arquitectura

## Flujo

```text
Cámara → MediaPipe detecta y recorta la mano → MobileNetV3 Small clasifica 4 gestos
       → filtro temporal y antirrepetición → flechas / F5 / Esc
```

La CNN clasifica directamente `open_hand`, `fist`, `victory` y `thumbs_up`. No se consulta lateralidad. Si MediaPipe no detecta una mano, el controlador libera el gesto y no envía teclas.

## Clases y acciones

| Clase CNN | Acción | Tecla |
|---|---|---|
| `open_hand` | Siguiente diapositiva | Flecha derecha |
| `fist` | Diapositiva anterior | Flecha izquierda |
| `victory` | Iniciar presentación | F5 |
| `thumbs_up` | Finalizar presentación | Esc, tras mantener 2 segundos |

## Entrenamiento

Se parte de recortes del dataset Zenodo para palma y puño. Los gestos V y pulgar arriba requieren capturas locales porque el conjunto de base no los incluye. La captura guarda solo recortes de la mano bajo la etiqueta elegida; admite hasta 16 ejemplos por clase y sesión. Se necesitan tres o más sesiones independientes para cada clase para hacer una separación por sesión entre entrenamiento, validación y prueba.

MobileNetV3 Small con pesos preentrenados ImageNet se ajusta con AdamW, aumentos moderados y parada temprana según pérdida de validación. Usa CUDA cuando PyTorch lo detecta. Se guardan pesos, métricas, matriz de confusión, manifiesto de sesiones e historial de épocas.

## Seguridad de comandos

El filtro requiere confianza mínima y varias predicciones iguales consecutivas. Cada pose dispara una sola vez hasta que se retire la mano o se cambie de pose. El comando Esc exige dos segundos. Las teclas van a la ventana activa: para que actúen sobre PowerPoint, hay que darle foco a PowerPoint.

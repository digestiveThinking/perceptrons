# Continuidad de sesión

## Estado actual del repo

**Rama activa**: `feat/perceptrons/core`
**Tests**: 54 pasando, 0 fallos
**Último commit**: `feat: add mse loss service`

**Rama en limbo**: `feat/perceptrons/kata1`
Contiene `GradientDescent` use case (generador) + primera versión de
`arco_pedagogico.md`. Se recuperará en Phase 11 (Katas) mediante merge.

---

## Lo que está construido (core)

| Fase | Qué | Estado |
|---|---|---|
| 0 | Scaffold, pyproject.toml, .gitignore | ✅ |
| 1 | `Weights`, `ActivationFunction`, `TrainingStep` (VOs) | ✅ |
| 2 | `IRenderer` (Protocol) + `NullRenderer` | ✅ |
| 3 | `Perceptron` ABC | ✅ |
| 4 | `McCullochPittsNeuron` (1943, threshold, sin aprendizaje) | ✅ |
| 5 | `RosenblattPerceptron` (1957, regla delta) | ✅ |
| 6 | `BackpropPerceptron` (sigmoid, compute_delta, apply_delta) | ✅ |
| 7 | `Layer` (colección de BackpropPerceptrons) | ✅ |
| 8 | `mse()` loss service | ✅ |

---

## Lo que viene — próximo paso concreto

**Phase 9: TrainNetwork** (`src/perceptrons/application/use_cases/train_network.py`)

Es la pieza que orquesta todo lo anterior. Sin ella, `BackpropPerceptron`
y `Layer` son mudos. Con ella, la red resuelve XOR — el problema que mató
el primer invierno de la IA y que Rosenblatt no pudo resolver.

El flujo que debe implementar:

```
1. Forward pass: encadenar layer.forward() por todas las capas
2. Error en salida: mse(output, target)
3. Backward pass: propagar deltas de salida → capas ocultas (regla de la cadena)
4. apply_delta en cada neurona de cada capa (de atrás hacia adelante)
5. Llamar renderer.on_epoch_end(epoch, loss) por cada época
6. Llamar renderer.on_training_complete() al terminar
```

El test de integración clave: **XOR converge**. Con 2 neuronas en capa oculta
y 1 en salida, tras ~2000 épocas, loss < 0.01 en los 4 casos de XOR.

Después de TrainNetwork:
- Phase 10: `ConsoleRenderer` + exports públicos (`src/perceptrons/__init__.py`)
- Luego: `/execute perceptrons/ui` (Textual TUI)
- Luego: Phase 11 — merge `feat/perceptrons/kata1` + facade katas

---

## Tono y decisiones que no perder

**Pedagógico, no técnico.** Este repo es para entender la IA, no para
ser eficiente. Cada decisión de diseño tiene una justificación histórica
o conceptual. El arco va de 1943 a 2012.

**Decisiones fijas que no reabrir:**
- `IRenderer` es Protocol (estructural), `Perceptron` es ABC (nominal).
  Razón: los renderers no *son* renderers, los perceptrones *son* perceptrones.
- `BackpropPerceptron.train_step()` lanza `NotImplementedError`.
  Razón: backprop es algoritmo de red, no de neurona. La excepción es la lección.
- `GradientDescent` usa generador Python (`steps()`), no threading ni queues.
  Razón: el TUI llama `next()` — control total del ritmo sin complejidad async en el domain.
- `Weights` es `frozen=True` con `tuple[float,...]` interno.
  Razón: los pesos en un instante son un hecho histórico, no se mutan.
- NumPy permitido solo en katas/application layer. Domain: zero imports externos.
- Renderer Option A: `on_step()` síncrono. Textual lo hace no-bloqueante
  internamente con `post_message()`.

**Werbos (1974)** describió backprop antes que Rumelhart, Hinton y Williams (1986).
Estos son redescubridores e implementadores en el momento correcto.
El documento `arco_pedagogico.md` (en `feat/perceptrons/kata1`) lo refleja.
Cuando se haga el merge, revisar que esta atribución se mantiene.

**El documento `arco_pedagogico.md`** debe actualizarse en cada fase con:
- El concepto histórico/matemático que representa
- El código concreto que lo implementa
- La sección "Próximo paso" actualizada

---

## Cómo reanudar mañana

1. Leer este fichero.
2. Confirmar rama activa: `git branch` → debe ser `feat/perceptrons/core`
3. Confirmar tests verdes: `uv run pytest -q`
4. Arrancar con `/execute perceptrons/core` y decirle que continúe en Phase 9 (TrainNetwork).

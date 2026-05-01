# Continuidad de sesión

## Estado actual del repo

**Rama activa**: `feat/perceptrons/core`
**Tests**: 70 pasando, 0 fallos
**Último commit**: `feat: add ConsoleRenderer and public API exports`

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
| 9 | `train_network` use case (forward + backward + chain rule) | ✅ |
| 10 | `ConsoleRenderer` + exports públicos (`__init__.py`) | ✅ |

---

## Lo que viene — próximo paso concreto

**Phase 11: Katas package** — merge de `feat/perceptrons/kata1`

Esa rama tiene el `GradientDescent` use case (generador Python: `steps()`)
y la primera versión de `arco_pedagogico.md`. El merge trae todo eso a core.

Pasos concretos:
1. `git merge feat/perceptrons/kata1` desde `feat/perceptrons/core`
2. Resolver conflictos (si los hay) con `train_network` / `arco_pedagogico`
3. Implementar `src/perceptrons/katas/gradient_descent.py` — facade student-facing:
   `from perceptrons.katas import GradientDescent` es el único import que necesita un alumno
4. Añadir `NullRenderer` como default en el facade
5. Exponer `run(max_steps)` en el facade
6. Actualizar `arco_pedagogico.md` con las fases 9 y 10

Después de Phase 11:
- `/execute perceptrons/ui` (Textual TUI — consume `train_network` y `GradientDescent`)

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
- `train_network` guarda todas las activaciones intermedias (`layer_outputs`).
  Razón: el backward pass las necesita. Es el coste de memoria de backprop —
  la lección es visible. El trade-off (memoria vs recompute) es análogo a
  gradient checkpointing.

**Werbos (1974)** describió backprop antes que Rumelhart, Hinton y Williams (1986).
Estos son redescubridores e implementadores en el momento correcto.
El documento `arco_pedagogico.md` (en `feat/perceptrons/kata1`) lo refleja.
Cuando se haga el merge, revisar que esta atribución se mantiene.

**El documento `arco_pedagogico.md`** debe actualizarse en cada fase con:
- El concepto histórico/matemático que representa
- El código concreto que lo implementa
- La sección "Próximo paso" actualizada

---

## Cómo reanudar

1. Leer este fichero.
2. Confirmar rama activa: `git branch` → debe ser `feat/perceptrons/core`
3. Confirmar tests verdes: `uv run pytest -q`
4. Arrancar con `/execute perceptrons/core` y decirle que continúe en Phase 11 (merge kata1 + facade katas).

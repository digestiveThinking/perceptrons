# Arco pedagógico — De McCulloch-Pitts a la retropropagación

Este documento sigue el avance del framework fase a fase, conectando cada
decisión de código con el concepto histórico o matemático que representa.
No es documentación técnica — es el hilo conductor para el alumno.

---

## Fase 0 — El andamio (sin historia todavía)

**Código**: `pyproject.toml`, estructura de carpetas, `pytest`, `ruff`, `mypy`.

Antes de construir una neurona necesitamos un lugar donde construirla. Esta
fase no tiene contenido neuronal — es el taller. Lo relevante aquí es la
arquitectura en tres capas que ya revela una intención:

```
domain/        ← las ideas puras (neuronas, pesos, activación)
application/   ← los procesos (entrenar, predecir)
infrastructure/← los adaptadores (cómo mostramos resultados)
```

Una neurona no debería saber si sus resultados se muestran en un terminal
o en una interfaz gráfica. Esa separación es la que hace intercambiable la
visualización — y es la misma separación que hace intercambiable una GPU
en una librería moderna.

---

## Fase 1 — Los ladrillos matemáticos (Value Objects)

**Código**: `Weights`, `ActivationFunction`, `TrainingStep`.

**`Weights`** — los pesos de conexión

Un perceptrón es, en su esencia, una suma ponderada:

```
salida = w₁·x₁ + w₂·x₂ + ... + wₙ·xₙ
```

`Weights` es el tipo que representa ese vector de pesos. Es inmutable
(`frozen=True`) porque los pesos en un instante dado son un hecho histórico
— no se modifican, se reemplazan por unos nuevos. Esto hace el aprendizaje
trazable: cada `train_step` produce unos pesos nuevos, nunca muta los anteriores.

**`ActivationFunction`** — la no-linealidad

Sin una función de activación, una red de cualquier profundidad colapsa a
una sola transformación lineal. La función de activación es lo que le da a
la red la capacidad de aprender fronteras no lineales.

| Función | Forma | Cuándo aparece |
|---|---|---|
| `step` | 0 o 1, brusca | McCulloch-Pitts, Rosenblatt |
| `sigmoid` | curva suave en (0,1) | Backprop — necesita ser diferenciable |
| `tanh` | curva suave en (-1,1) | Alternativa a sigmoid, simétrica |
| `relu` | 0 o lineal | Redes modernas (2010+) |

El salto de `step` a `sigmoid` es el salto de 1957 a 1986. La función
escalón no es diferenciable — no puedes calcular su gradiente. Sigmoid sí.
Eso es lo que hace posible la retropropagación.

**`TrainingStep`** — la observabilidad

Cinco valores en un instante: posición, valor de la función, gradiente,
learning rate, número de paso. Es el "fotograma" del entrenamiento. El TUI
lo recibirá por cada paso y lo mostrará al alumno en tiempo real.

---

## Fase 2 — El contrato de visualización (IRenderer + NullRenderer)

**Código**: `IRenderer` (Protocol), `NullRenderer`.

Una neurona no debería saber que existe una pantalla. `IRenderer` es el
contrato que separa el mundo matemático del mundo visual:

```python
renderer.on_step(training_step)    # "algo pasó, aquí están los datos"
renderer.on_epoch_end(epoch, loss) # "terminó una vuelta completa"
renderer.on_training_complete()    # "ya está"
```

`NullRenderer` es el silencio — útil en tests donde nadie necesita ver nada.
`TextualRenderer` (en el dominio `ui/`) es la pantalla interactiva. El core
no sabe cuál está conectado. Eso es el patrón Adapter aplicado a la visualización.

---

## Fase 3 — El contrato neuronal (Perceptron ABC)

**Código**: `Perceptron` (clase abstracta).

Toda neurona en este framework, independientemente de su época histórica,
debe responder a dos preguntas:

- `forward(inputs)` → ¿qué output produces dado este input?
- `train_step(inputs, target)` → ¿cómo te ajustas dado este error?

Y exponer dos propiedades:

- `weights` → ¿cuáles son tus conexiones ahora mismo?
- `bias` → ¿cuál es tu sesgo?

Esto es un **ABC** (clase base abstracta), no un Protocol, porque las
neuronas *son* perceptrones — relación de identidad, no de estructura.
`isinstance(nodo, Perceptron)` tiene significado semántico real.

La diferencia con Protocol: si olvidas implementar `forward()` en una
subclase, Python te lo dice en el momento de definir la clase, no cuando
la llamas. El error llega antes.

---

## Fase 4 — 1943: McCulloch-Pitts (la lógica sin aprendizaje)

**Código**: `McCullochPittsNeuron`.

Warren McCulloch (neurofisiólogo) y Walter Pitts (matemático) propusieron
en 1943 el primer modelo matemático de neurona biológica. La idea era
radical: el pensamiento podría ser computación lógica ejecutada por células.

Su neurona tiene tres partes:
1. **Entradas** — señales binarias (0 o 1)
2. **Pesos** — la importancia de cada entrada (fijados por el programador)
3. **Umbral** — si la suma ponderada lo supera, la neurona dispara (output=1)

```python
nodo = McCullochPittsNeuron(n_inputs=2, threshold=0.7)
nodo.set_weights(Weights((0.5, 0.5)))

nodo.forward(Weights((1.0, 1.0)))  # 0.5+0.5=1.0 > 0.7 → dispara: 1
nodo.forward(Weights((1.0, 0.0)))  # 0.5+0.0=0.5 < 0.7 → silencio: 0
```

Con este mecanismo se puede construir cualquier puerta lógica (AND, OR, NOT)
simplemente ajustando pesos y umbral a mano.

La importancia de esto tiene raíces filosóficas profundas. Boole (1854)
demostró que con AND, OR y NOT se podía modelar cualquier proposición lógica.
Frege (1879) fue más lejos: formalizó la lógica de predicados, mostrando que
las matemáticas podían fundarse en lógica pura. Esto desencadenó el programa
de Hilbert — ¿puede formalizarse toda la matemática? Gödel respondió en 1931
que no del todo (teorema de incompletitud). Y fue precisamente para responder
al problema de decisión de Hilbert que Turing propuso en 1936 la máquina
universal de cómputo — un argumento matemático que Von Neumann materializó
en arquitectura real, iniciando la era de la informática.

McCulloch y Pitts cerraron el círculo: si las neuronas implementan lógica,
y la lógica puede computar cualquier función computable, el cerebro es
—al menos en conjetura— una computadora. Su paper de 1943 se titula
literalmente *"A Logical Calculus of the Ideas Immanent in Nervous Activity"*.

**Lo que no puede hacer**: aprender. Los pesos los fija el programador.
Si el problema cambia, el programador tiene que reajustar. No hay autonomía.

**Por qué `threshold` y no `bias`**: fidelidad histórica. El paper de 1943
habla de umbral de activación — el concepto viene de la biología del nervio.
El sesgo (`bias`) como parámetro aprendible aparece más tarde.

---

## Fase 5 — 1957: Rosenblatt (el primer aprendizaje)

**Código**: `RosenblattPerceptron`.

Frank Rosenblatt añadió lo que faltaba: una regla de aprendizaje. El
perceptrón ya no necesita que el programador fije los pesos — los aprende
solo a partir de ejemplos etiquetados.

La **regla delta** es el corazón:

```
error  = target - output          # ¿me equivoqué? ¿cuánto?
w_i   += lr * error * x_i        # ajusta cada peso proporcionalmente
bias  += lr * error               # ajusta el sesgo también
```

Si la predicción fue correcta (error=0), nada cambia. Si fue incorrecta,
los pesos se mueven en la dirección que habría producido la respuesta correcta.

```python
p = RosenblattPerceptron(n_inputs=2, lr=0.1)
for _ in range(50):
    for inputs, target in datos_AND:
        p.train_step(inputs, target)
# Después de 50 epochs, p clasifica AND correctamente sin que nadie
# le haya dicho cuáles deben ser los pesos.
```

**El teorema de convergencia de Rosenblatt**: si los datos son linealmente
separables, el perceptrón convergerá en un número finito de pasos. Esto
fue un resultado matemático riguroso — no heurística.

**El límite**: XOR no es linealmente separable. Ningún perceptrón de
Rosenblatt puede aprenderlo. Minsky y Papert lo demostraron en 1969, lo
que causó el primer invierno de la IA.

---

## Fase 6 — 1986: Backprop (el aprendizaje en capas)

**Código**: `BackpropPerceptron`.

La solución al problema de XOR ya se sabía desde los 70: apilar capas.
Una capa oculta puede crear representaciones internas que hagan separable
lo que no lo era en el espacio original. El problema era cómo entrenar
esas capas intermedias — nadie les da el target directamente.

**Paul Werbos** describió la retropropagación en su tesis doctoral en
Harvard en 1974 — incluyendo la aplicación de la regla de la cadena a
redes neuronales con la claridad suficiente para implementarla. Cayó en
el vacío: el campo estaba en su primer invierno y nadie quería saber nada
de neuronas artificiales.

Doce años después, Rumelhart, Hinton y Williams redescubrieron e
implementaron el mismo mecanismo en un contexto distinto — hardware más
capaz, comunidad hambrienta, momento correcto — y publicaron el paper de
1986 que encendió la revolución. Su mérito fue real: lo formalizaron,
lo experimentaron, y lo pusieron en manos de quien podía usarlo.
Pero el algoritmo es de Werbos.

Los tres propagan el error hacia atrás por todas las capas usando la regla
de la cadena del cálculo diferencial.

Para que esto funcione, la función de activación debe ser diferenciable.
`step` no lo es — de ahí el salto a `sigmoid`:

```
σ(x) = 1 / (1 + e⁻ˣ)
σ'(x) = σ(x) · (1 - σ(x)) = output · (1 - output)
```

La derivada de sigmoid se puede calcular desde el output — no hace
falta guardar la entrada. Eso simplifica mucho la implementación.

El delta de cada neurona:
```
δ = (target - output) · output · (1 - output)
  = error · σ'(output)
```

A diferencia de Rosenblatt, `BackpropPerceptron` no puede entrenarse
solo — necesita que alguien le pase su delta desde afuera:

```python
# Lo que NO puede hacer:
neurona.train_step(inputs, target)  # → NotImplementedError

# Lo que SÍ puede hacer:
delta = neurona.compute_delta(target=1.0, output=0.7)
neurona.apply_delta(delta, inputs, lr=0.1)
```

`train_step` lanza `NotImplementedError` con el mensaje
*"requires layer context"*. Esa excepción es una lección: backprop
es un algoritmo de red, no de neurona. El delta de una capa oculta
depende de los deltas de la capa siguiente.

---

## Fase 7 — La capa como unidad de composición

**Código**: `Layer`.

Una `Layer` es una colección ordenada de `BackpropPerceptron`. El forward
es un map sobre todas las neuronas:

```python
capa = Layer(n=3, n_inputs=2, activation=sigmoid)
output = capa.forward(Weights((1.0, 0.5)))  # → Weights con 3 valores
```

Cada neurona ve las mismas entradas y produce su propia salida. El output
de la capa es el conjunto de esas salidas — que se convierte en el input
de la siguiente capa.

Sin numpy. Sin matrices. Solo un bucle Python sobre neuronas. Eso es
exactamente lo que hace numpy por dentro, pero encapsulado en operaciones
vectorizadas que los humanos no ven. Aquí lo vemos todo.

---

## Fase 8 — El Error Cuadrático Medio (MSE)

**Código**: `mse()` en `domain/services/loss.py`.

```
MSE = Σ(predicción - target)² / n
```

La función de pérdida convierte "qué tan equivocada está la red" en un
número que el descenso de gradiente puede minimizar. Sin ella no hay
dirección en la que mejorar.

**Por qué al cuadrado**: hace los errores positivos y penaliza los errores
grandes desproporcionadamente — empuja más cuando la red está muy equivocada.

**Por qué diferenciable**: el descenso de gradiente necesita la derivada
de la pérdida respecto a cada peso. `(p-t)²` tiene derivada `2(p-t)`.
El valor absoluto `|p-t|` no es diferenciable en 0.

MSE no se pasa directamente a `compute_delta` — se usa su derivada
`(output - target)`, que ya está implícita en la fórmula del delta.

---


## Próximo paso — TrainNetwork (el algoritmo completo)

Lo que viene a continuación es la orquestación: alguien tiene que coordinar
el forward pass a través de todas las capas, calcular los deltas desde la
salida hacia la entrada, y aplicar las correcciones en orden inverso.

Ese alguien es `TrainNetwork`. Es donde todas las piezas anteriores se
convierten en un sistema que aprende solo — y donde el problema XOR,
que mató el primer invierno de la IA, por fin se resuelve.

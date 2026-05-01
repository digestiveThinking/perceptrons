import random

from perceptrons import ConsoleRenderer, Layer, NullRenderer, Weights, train_network

seed_input = input("Seed (Enter para aleatorio): ").strip()
lr = float(input("Learning rate: "))
epochs = int(input("Epochs: "))
mostrar = input("¿Mostrar pérdida por época? (s/n): ").strip().lower() == "s"

if seed_input:
    random.seed(int(seed_input))

X = [Weights((0.0, 0.0)), Weights((0.0, 1.0)), Weights((1.0, 0.0)), Weights((1.0, 1.0))]
y = [[0.0], [1.0], [1.0], [0.0]]

hidden = Layer(n=2, n_inputs=2)
output = Layer(n=1, n_inputs=2)

renderer = ConsoleRenderer() if mostrar else NullRenderer()
train_network([hidden, output], X, y, lr=lr, epochs=epochs, renderer=renderer)

print("\nXOR tras entrenamiento:")
print(f"  0 XOR 0 = {output.forward(hidden.forward(Weights((0.0, 0.0))))[0]:.4f}  (esperado: 0)")
print(f"  0 XOR 1 = {output.forward(hidden.forward(Weights((0.0, 1.0))))[0]:.4f}  (esperado: 1)")
print(f"  1 XOR 0 = {output.forward(hidden.forward(Weights((1.0, 0.0))))[0]:.4f}  (esperado: 1)")
print(f"  1 XOR 1 = {output.forward(hidden.forward(Weights((1.0, 1.0))))[0]:.4f}  (esperado: 0)")

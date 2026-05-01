from perceptrons.domain.entities.layer import Layer
from perceptrons.domain.ports.renderer import IRenderer
from perceptrons.domain.services.loss import mse
from perceptrons.domain.value_objects.weights import Weights


def train_network(
    layers: list[Layer],
    X: list[Weights],
    y: list[list[float]],
    lr: float,
    epochs: int,
    renderer: IRenderer,
) -> None:
    for epoch in range(epochs):
        epoch_losses: list[float] = []

        for x, targets in zip(X, y, strict=True):
            # ── Forward pass ────────────────────────────────────────────────
            # Collect the output of every layer so the backward pass can
            # reference them without recomputing.
            layer_outputs: list[Weights] = [x]
            for layer in layers:
                layer_outputs.append(layer.forward(layer_outputs[-1]))

            epoch_losses.append(mse(list(layer_outputs[-1]), targets))

            # ── Backward pass ────────────────────────────────────────────────
            # We compute ALL deltas first (using current weights), then apply
            # them all. This prevents an early weight update from corrupting
            # the error signal still propagating through earlier layers.

            # Output layer: δᵢ = (targetᵢ - outputᵢ) · σ'(outputᵢ)
            # σ'(output) = output · (1 − output)  [sigmoid derivative]
            output_layer = layers[-1]
            output_out = layer_outputs[-1]
            all_deltas: list[list[float]] = [[
                neuron.compute_delta(t, o)
                for neuron, t, o in zip(
                    output_layer.neurons, targets, output_out, strict=True
                )
            ]]

            # Hidden layers — chain rule, from last hidden to first:
            # The error signal reaching neuron j in layer l is the weighted
            # sum of the deltas from layer l+1:
            #   error_j = Σᵢ (δᵢ_next · w_ij_next)
            # Then scale by the local derivative:
            #   δⱼ = error_j · outputⱼ · (1 − outputⱼ)
            for layer_idx in range(len(layers) - 2, -1, -1):
                layer = layers[layer_idx]
                layer_out = layer_outputs[layer_idx + 1]
                next_layer = layers[layer_idx + 1]
                next_deltas = all_deltas[0]

                layer_deltas = [
                    sum(
                        next_deltas[i] * next_layer.neurons[i].weights[j]
                        for i in range(len(next_layer.neurons))
                    ) * out_j * (1.0 - out_j)
                    for j, out_j in enumerate(layer_out)
                ]
                # Prepend so that all_deltas[k] always aligns with layers[k]
                all_deltas.insert(0, layer_deltas)

            # Apply: w_i += lr · δ · xᵢ  (and bias += lr · δ)
            for layer_idx, layer in enumerate(layers):
                inputs = layer_outputs[layer_idx]
                for neuron, delta in zip(
                    layer.neurons, all_deltas[layer_idx], strict=True
                ):
                    neuron.apply_delta(delta, inputs, lr)

        renderer.on_epoch_end(epoch, sum(epoch_losses) / len(epoch_losses))

    renderer.on_training_complete()

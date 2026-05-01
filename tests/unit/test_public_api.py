import perceptrons


def test_mcculloch_pitts_is_exported() -> None:
    assert hasattr(perceptrons, "McCullochPittsNeuron")


def test_rosenblatt_is_exported() -> None:
    assert hasattr(perceptrons, "RosenblattPerceptron")


def test_backprop_perceptron_is_exported() -> None:
    assert hasattr(perceptrons, "BackpropPerceptron")


def test_layer_is_exported() -> None:
    assert hasattr(perceptrons, "Layer")


def test_train_network_is_exported() -> None:
    assert hasattr(perceptrons, "train_network")


def test_weights_is_exported() -> None:
    assert hasattr(perceptrons, "Weights")


def test_activation_functions_are_exported() -> None:
    assert hasattr(perceptrons, "step")
    assert hasattr(perceptrons, "sigmoid")
    assert hasattr(perceptrons, "tanh")
    assert hasattr(perceptrons, "relu")

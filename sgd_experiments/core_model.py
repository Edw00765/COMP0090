from pathlib import Path

import torch
from torch import Tensor, nn

# This class defines our neural network architecture, It is a simple feedforward network with ReLU activations and a final linear layer to output a single value.
class RungeMLP(nn.Module):
    def __init__(self, hidden_widths: tuple[int, ...] = (32, 32)) -> None:
        super().__init__()
        self.hidden_widths = hidden_widths
        layers: list[nn.Module] = []
        previous = 1 # the input is a single scalar, so the first layer has one input feature
        for width in hidden_widths:
            layers.extend([nn.Linear(previous, width), nn.ReLU()])
            previous = width
        layers.append(nn.Linear(previous, 1))
        self.layers = nn.Sequential(*layers)
        self.to(dtype=torch.float64, device="cpu")

    def forward(self, x: Tensor) -> Tensor:
        return self.layers(x)

# This function simply returns our specified Runge function, which is used as the target for regression tasks in part B
def runge(x: Tensor) -> Tensor:
    return 1.0 / (1.0 + x.square())


def half_squared_loss(predictions: Tensor, targets: Tensor) -> Tensor:
    return 0.5 * (predictions - targets).square().mean()

# simply returns the network's parameter, including it's weights and biases that are trainable (the parameters with respect to which we want derivatives)
def trainable_parameters(model: nn.Module) -> tuple[nn.Parameter, ...]:
    parameters = tuple(p for p in model.parameters() if p.requires_grad)
    if not parameters:
        raise ValueError("The model must have at least one trainable parameter.")
    return parameters

# This function computes the gradient of output with respect to the model's parameters, then combines all those gradients into one vector.
def get_gradients(output: Tensor, parameters: tuple[nn.Parameter, ...]) -> Tensor:
    gradients = torch.autograd.grad(output, parameters) # calculates the derivatives of a scalar output, with respect to the parameters
    return torch.cat([gradient.reshape(-1) for gradient in gradients]).detach()

# This function is used to compute a seperate loss gradient for every dataset record
def per_example_gradients(model: nn.Module, x: Tensor, y: Tensor) -> Tensor:
    # Inputs can have any number of features (N, d); targets are one number per record (N, 1).
    if x.ndim != 2 or len(x) == 0 or y.shape != (len(x), 1):
        raise ValueError("Inputs must be a nonempty (N, d) tensor and targets (N, 1).")
    parameters = trainable_parameters(model) # we fetch the parameters that we want to differentiate in respect to
    with torch.enable_grad():
        # Here we go through the dataset one example at a time and calculate that example's loss gradient, and save the gradient vector in a list called rows.
        rows = [
            get_gradients(
                half_squared_loss(model(x_i.unsqueeze(0)), y_i.unsqueeze(0)),
                parameters,
            )
            for x_i, y_i in zip(x, y, strict=True)
        ]
    return torch.stack(rows) # One row will be one input's loss gradient

# This function calculates the derivative of one prediction with respect to every trainable parameter, essentially telling us how
# the prediction would change if we changed each parameter. x can be (N, 1) or (N, d); the model must output one number per input.
def prediction_jacobian(model: nn.Module, x: Tensor) -> Tensor:
    parameters = trainable_parameters(model)
    with torch.enable_grad():
        return torch.stack([
            get_gradients(model(x_i.unsqueeze(0)).squeeze(), parameters)
            for x_i in x
        ])
    # This returns the jacobian matrix, where each column corresponds to a parameter, showing how the prediction changes with respect to the parameter

# This function creates two datasets from the same inputs which is our shared minimum dataset.
# One will have the a duplicate of exact outputs from the model
# The other will be the same as the exact fit dataset, but altered slightly by an offset, creating a conflicting pair that should be able to negate each other
def shared_minimum_datasets(model: nn.Module, x: Tensor, delta: float = 0.1) -> dict[str, tuple[Tensor, Tensor]]:
    with torch.no_grad():
        c = model(x).detach().clone() # c now stores the model's current prediction. 
    repeated_x = x.repeat_interleave(2, dim=0)
    exact_y = c.repeat_interleave(2, dim=0)
    offsets = torch.tensor([-delta, delta], dtype=c.dtype, device=c.device)
    conflict_y = exact_y + offsets.repeat(len(x)).reshape(-1, 1)
    return {
        "exact_fit": (repeated_x, exact_y),
        "active_conflict": (repeated_x, conflict_y),
    }

# This function estimates the noise in the gradient by drawing multiple minibatches from the dataset and calculating the variance
# minibatch_sizes is the sizes of minibatches we want to draw from the whole sample
# num_minibatch is the number of minibatches we want to draw for each size
# chunk_size is simply the number of minibatches we want to draw at once to manage memory and speed
def estimate_noise(gradients: Tensor, minibatch_sizes: tuple[int, ...], num_minibatch: int, seed: int, chunk_size: int = 500,
                    paired: bool = False,
) -> list[dict[str, int | float]]:
    if gradients.device.type != "cpu" or not torch.isfinite(gradients).all():
        raise ValueError("gradients must be finite CPU tensors.")
    if num_minibatch < 2 or chunk_size < 1 or not minibatch_sizes or any(m < 1 for m in minibatch_sizes):
        raise ValueError("Need positive batch sizes/chunk size and at least two draws.")
    
    gradients = gradients.detach() # This is the matrix shaped (N examples, P parameters), which contains the gradient of the loss with respect to each parameter for each example in the dataset
    generator = torch.Generator(device="cpu").manual_seed(seed)
    num_gradients = len(gradients)
    full_gradient = gradients.mean(dim=0)
    centered = gradients - full_gradient
    noise_scale = centered.square().sum(dim=1).mean().item()
    estimates = []


    for minibatch_size in minibatch_sizes:
        minibatch_noises = [] # This will store the measured noise for each minibatch we draw, each value is the squared difference between one minibatch's average gradient and the full batch gradient
        for start in range(0, num_minibatch, chunk_size):
            sample_count = min(chunk_size, num_minibatch - start)
            if paired:
                pair_ids = torch.randint(num_gradients // 2, (sample_count, minibatch_size // 2), generator=generator)
                first = 2 * pair_ids
                indices = torch.stack((first, first + 1), dim=-1).flatten(start_dim=1)
            else:
                indices = torch.randint(num_gradients, (sample_count, minibatch_size), generator=generator)
            
            indices_count = torch.zeros((sample_count, num_gradients), dtype=gradients.dtype) # This creates a tensor to count how many times each gradient is selected in that one minibatch
            indices_count.scatter_add_(1, indices, torch.ones_like(indices, dtype=gradients.dtype)) # For every index selected, we add 1 to the corresponding position in indices_count, so we know how many times each gradient was selected in that minibatch
            batch_gradients = (indices_count @ gradients) / minibatch_size # This calculates the average gradient for that minibatch by multiplying the count of each gradient by the gradient itself, and dividing by batch size
            minibatch_noises.append((batch_gradients - full_gradient).square().sum(dim=1))
        squared_distances = torch.cat(minibatch_noises)
        estimates.append({
            "minibatch_size": minibatch_size,
            "num_minibatch": num_minibatch,
            "measured_noise": squared_distances.mean().item(),
            "predicted_noise": noise_scale / minibatch_size,
            "mc_standard_error": (squared_distances.std(unbiased=True) / num_minibatch**0.5).item(),
        })
    return estimates


def save_checkpoint(model: RungeMLP, path: Path, seed: int, step: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(),
        "hidden_widths": list(model.hidden_widths),
        "seed": seed,
        "step": step,
        "dtype": "float64",
    }, path)


def load_checkpoint(path: str | Path) -> RungeMLP:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = RungeMLP(tuple(checkpoint["hidden_widths"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval()

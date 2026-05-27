# Car-Evaluation-with-a-Single-Layer-Network
Car Evaluation with a Single-Layer Network
# Auto-generated setup cell for Colab-only upload workflow.
"""
Experiment 4: Single Layer Neural Network for Car Evaluation Dataset
Seed: 135
"""

from pathlib import Path
import subprocess
import sys
from typing import Dict, List, Tuple

# Constants
EXPERIMENT_DIR = Path("/content/experiment_4_seed135")

# File contents mapping
FILES: Dict[str, str] = {
    "run_car_mlp.py": '''"""Experiment 4 entry point for single-layer neural network."""

from pathlib import Path
from typing import Dict, Any, List

from experiment_support import (
    build_experiment_profile,
    expected_output_files,
    run_experiment,
    validate_config,
)


# Experiment Configuration
EXPERIMENT_CONFIG: Dict[str, Any] = {
    "experiment_name": "experiment_4_seed135",
    "task_requirement": "Use a single layer network",
    "dataset_name": "car_evaluation",
    "random_seed": 135,
    "test_size": 0.28,
    "validation_size": 0.18,
    "batch_size": 64,
    "activation": "relu",
    "force_single_layer": True,
    "hyperparameter_grid": [
        {"hidden_neurons": [], "learning_rate": 0.040, "epochs": 140, "dropout_rate": 0.0},
        {"hidden_neurons": [], "learning_rate": 0.020, "epochs": 220, "dropout_rate": 0.0},
        {"hidden_neurons": [], "learning_rate": 0.010, "epochs": 320, "dropout_rate": 0.0},
        {"hidden_neurons": [], "learning_rate": 0.006, "epochs": 420, "dropout_rate": 0.0},
    ],
}


def get_config() -> Dict[str, Any]:
    """Expose the experiment configuration for tests and documentation."""
    return EXPERIMENT_CONFIG


def experiment_profile() -> Dict[str, Any]:
    """Return a compact summary of the assigned task and model design."""
    return build_experiment_profile(EXPERIMENT_CONFIG)


def validate_experiment_configuration() -> bool:
    """Verify that the folder matches its assigned requirement."""
    return validate_config(EXPERIMENT_CONFIG)


if __name__ == "__main__":
    run_experiment(EXPERIMENT_CONFIG, Path(__file__).resolve().parent)
''',

    "experiment_support.py": '''"""
Shared training utilities for the five experiment folders.

This module provides common functionality for:
- Dataset loading and preprocessing
- Model training and evaluation
- Hyperparameter search
- Result visualization and reporting
"""

from __future__ import annotations

import json
import random
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    classification_report,
    confusion_matrix,
    f1_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

try:
    from torchvision import datasets
except ImportError:
    datasets = None


# Constants
DEVICE = torch.device("cpu")
COLUMN_NAMES = ["buying", "maint", "doors", "persons", "lug_boot", "safety", "class"]
CAR_DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/car/car.data"
OUTPUT_DIR_NAME = "outputs"
DATA_DIR_NAME = "data"


def expected_output_files() -> List[str]:
    """Return the list of files produced by a successful run."""
    return [
        "best_hyperparameters.json",
        "best_model_learning_curve.png",
        "classification_report.txt",
        "dataset_split_summary.json",
        "hyperparameter_search_results.csv",
        "hyperparameter_validation_accuracy.png",
        "test_confusion_matrix.png",
    ]


def build_experiment_profile(config: Dict[str, Any]) -> Dict[str, Any]:
    """Create a compact metadata summary for documentation and testing."""
    return {
        "experiment_name": config["experiment_name"],
        "task_requirement": config["task_requirement"],
        "dataset_name": config["dataset_name"],
        "activation": config["activation"],
        "force_single_layer": config["force_single_layer"],
        "dropout_rates": sorted({float(item["dropout_rate"]) for item in config["hyperparameter_grid"]}),
        "epoch_values": sorted({int(item["epochs"]) for item in config["hyperparameter_grid"]}),
        "hidden_layer_counts": sorted({len(item["hidden_neurons"]) for item in config["hyperparameter_grid"]}),
    }


def validate_config(config: Dict[str, Any]) -> bool:
    """Ensure each experiment matches its assigned requirement."""
    profile = build_experiment_profile(config)
    task = profile["task_requirement"]

    validation_rules = {
        "Add dropout in hidden layers": lambda: _validate_dropout_config(profile),
        "Use tanh instead of ReLU": lambda: _validate_tanh_config(profile),
        "Use sigmoid instead of ReLU": lambda: _validate_sigmoid_config(profile),
        "Use a single layer network": lambda: _validate_single_layer_config(profile),
        "Use only 5 epochs with MNIST dataset": lambda: _validate_mnist_config(profile),
    }

    if task not in validation_rules:
        raise ValueError(f"Unknown task requirement: {task}")

    validation_rules[task]()
    return True


def _validate_dropout_config(profile: Dict[str, Any]) -> None:
    """Validate dropout experiment configuration."""
    if profile["dataset_name"] != "car_evaluation":
        raise ValueError("The dropout experiment should use the Car Evaluation dataset.")
    if profile["activation"] != "relu":
        raise ValueError("The dropout experiment should keep ReLU as the activation.")
    if max(profile["dropout_rates"]) <= 0.0:
        raise ValueError("The dropout experiment must use positive dropout rates.")
    if min(profile["hidden_layer_counts"]) < 1:
        raise ValueError("The dropout experiment must keep at least one hidden layer.")


def _validate_tanh_config(profile: Dict[str, Any]) -> None:
    """Validate tanh activation experiment configuration."""
    if profile["activation"] != "tanh":
        raise ValueError("The tanh experiment must use tanh activations.")
    if any(rate != 0.0 for rate in profile["dropout_rates"]):
        raise ValueError("The tanh experiment should not add dropout as its main change.")


def _validate_sigmoid_config(profile: Dict[str, Any]) -> None:
    """Validate sigmoid activation experiment configuration."""
    if profile["activation"] != "sigmoid":
        raise ValueError("The sigmoid experiment must use sigmoid activations.")
    if any(rate != 0.0 for rate in profile["dropout_rates"]):
        raise ValueError("The sigmoid experiment should not add dropout as its main change.")


def _validate_single_layer_config(profile: Dict[str, Any]) -> None:
    """Validate single-layer network experiment configuration."""
    if not profile["force_single_layer"]:
        raise ValueError("The single-layer experiment must mark itself as single-layer.")
    if max(profile["hidden_layer_counts"]) != 0:
        raise ValueError("The single-layer experiment must not define hidden layers.")


def _validate_mnist_config(profile: Dict[str, Any]) -> None:
    """Validate MNIST experiment configuration."""
    if profile["dataset_name"] != "mnist":
        raise ValueError("The MNIST experiment must use the MNIST dataset.")
    if profile["epoch_values"] != [5]:
        raise ValueError("Every MNIST configuration must run for exactly 5 epochs.")


def ensure_directory(path: Path) -> None:
    """Create a directory and all its parents when needed."""
    path.mkdir(parents=True, exist_ok=True)


def set_reproducibility(seed: int) -> None:
    """Seed the random generators used during training."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_activation_module(name: str) -> nn.Module:
    """Map a configured activation name to a PyTorch activation layer."""
    activation_map = {
        "relu": nn.ReLU,
        "tanh": nn.Tanh,
        "sigmoid": nn.Sigmoid,
    }
    if name not in activation_map:
        raise ValueError(f"Unsupported activation: {name}")
    return activation_map[name]()


class ConfigurableMLP(nn.Module):
    """Multi-layer perceptron whose hidden layout is defined by the configuration."""

    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_neurons: List[int],
        activation_name: str,
        dropout_rate: float
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = []
        in_features = input_dim

        for hidden_units in hidden_neurons:
            layers.append(nn.Linear(in_features, hidden_units))
            layers.append(get_activation_module(activation_name))
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            in_features = hidden_units

        layers.append(nn.Linear(in_features, num_classes))
        self.network = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        return self.network(inputs)


def load_car_dataframe(data_dir: Path) -> pd.DataFrame:
    """Load the Car Evaluation dataset from cache or UCI source."""
    ensure_directory(data_dir)
    cached_path = data_dir / "car.data"

    if cached_path.exists():
        return pd.read_csv(cached_path, header=None, names=COLUMN_NAMES)

    dataframe = pd.read_csv(CAR_DATA_URL, header=None, names=COLUMN_NAMES)
    dataframe.to_csv(cached_path, header=False, index=False)
    return dataframe


def prepare_car_dataset_bundle(config: Dict[str, Any], base_dir: Path) -> Dict[str, Any]:
    """Encode and split the Car Evaluation dataset."""
    dataframe = load_car_dataframe(base_dir / DATA_DIR_NAME)
    x_raw = dataframe.drop(columns=["class"])
    y_raw = dataframe["class"]

    encoder = OneHotEncoder(sparse_output=False, handle_unknown="ignore")
    x_encoded = encoder.fit_transform(x_raw).astype(np.float32)

    class_names = sorted(y_raw.unique().tolist())
    class_to_index = {name: idx for idx, name in enumerate(class_names)}
    y_encoded = y_raw.map(class_to_index).to_numpy(dtype=np.int64)

    # Split data
    x_train_val, x_test, y_train_val, y_test = train_test_split(
        x_encoded,
        y_encoded,
        test_size=config["test_size"],
        random_state=config["random_seed"],
        stratify=y_encoded,
    )

    x_train, x_val, y_train, y_val = train_test_split(
        x_train_val,
        y_train_val,
        test_size=config["validation_size"],
        random_state=config["random_seed"],
        stratify=y_train_val,
    )

    return {
        "x_train": x_train,
        "x_val": x_val,
        "x_test": x_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "class_names": class_names,
        "input_dim": int(x_encoded.shape[1]),
        "num_classes": len(class_names),
        "split_strategy": "stratified_random_split",
    }


def prepare_mnist_dataset_bundle(config: Dict[str, Any], base_dir: Path) -> Dict[str, Any]:
    """Load the MNIST dataset, flatten images, and create a validation split."""
    if datasets is None:
        raise ImportError("torchvision is required for the MNIST experiment.")

    data_dir = base_dir / DATA_DIR_NAME
    ensure_directory(data_dir)

    train_dataset = datasets.MNIST(root=data_dir, train=True, download=True)
    test_dataset = datasets.MNIST(root=data_dir, train=False, download=True)

    # Prepare data
    x_full = train_dataset.data.numpy().reshape(-1, 28 * 28).astype(np.float32) / 255.0
    y_full = train_dataset.targets.numpy().astype(np.int64)
    x_test = test_dataset.data.numpy().reshape(-1, 28 * 28).astype(np.float32) / 255.0
    y_test = test_dataset.targets.numpy().astype(np.int64)

    x_train, x_val, y_train, y_val = train_test_split(
        x_full,
        y_full,
        test_size=config["validation_size"],
        random_state=config["random_seed"],
        stratify=y_full,
    )

    return {
        "x_train": x_train,
        "x_val": x_val,
        "x_test": x_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "class_names": [str(i) for i in range(10)],
        "input_dim": 28 * 28,
        "num_classes": 10,
        "split_strategy": "official_test_set_with_stratified_validation_split",
    }


def prepare_dataset_bundle(config: Dict[str, Any], base_dir: Path) -> Dict[str, Any]:
    """Dispatch to the appropriate dataset loader."""
    loaders = {
        "car_evaluation": prepare_car_dataset_bundle,
        "mnist": prepare_mnist_dataset_bundle,
    }
    if config["dataset_name"] not in loaders:
        raise ValueError(f"Unsupported dataset: {config['dataset_name']}")
    return loaders[config["dataset_name"]](config, base_dir)


def compute_class_weights(y_train: np.ndarray, num_classes: int) -> torch.Tensor:
    """Use inverse-frequency class weights for balanced optimization."""
    counts = np.bincount(y_train, minlength=num_classes).astype(np.float32)
    weights = len(y_train) / (num_classes * counts)
    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


def create_data_loader(
    x_values: np.ndarray,
    y_values: np.ndarray,
    batch_size: int
) -> DataLoader:
    """Build a shuffled DataLoader for mini-batch optimization."""
    features = torch.tensor(x_values, dtype=torch.float32)
    labels = torch.tensor(y_values, dtype=torch.long)
    dataset = TensorDataset(features, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)


def evaluate_model(
    model: nn.Module,
    x_values: np.ndarray,
    y_values: np.ndarray
) -> Tuple[float, float, np.ndarray]:
    """Return accuracy, macro F1, and predictions for a data split."""
    model.eval()
    with torch.no_grad():
        logits = model(torch.tensor(x_values, dtype=torch.float32, device=DEVICE))
        predictions = torch.argmax(logits, dim=1).cpu().numpy()

    accuracy = float(np.mean(predictions == y_values))
    macro_f1 = float(f1_score(y_values, predictions, average="macro", zero_division=0))
    return accuracy, macro_f1, predictions


def compute_split_loss(
    model: nn.Module,
    criterion: nn.Module,
    x_values: np.ndarray,
    y_values: np.ndarray
) -> float:
    """Compute the weighted cross-entropy loss for a data split."""
    model.eval()
    with torch.no_grad():
        inputs = torch.tensor(x_values, dtype=torch.float32, device=DEVICE)
        labels = torch.tensor(y_values, dtype=torch.long, device=DEVICE)
        logits = model(inputs)
        return float(criterion(logits, labels).item())


def train_one_model(
    dataset_bundle: Dict[str, Any],
    config: Dict[str, Any],
    search_config: Dict[str, Any]
) -> Dict[str, Any]:
    """Train one hyperparameter configuration and collect its history."""
    model = ConfigurableMLP(
        input_dim=dataset_bundle["input_dim"],
        num_classes=dataset_bundle["num_classes"],
        hidden_neurons=search_config["hidden_neurons"],
        activation_name=config["activation"],
        dropout_rate=search_config["dropout_rate"],
    ).to(DEVICE)

    class_weights = compute_class_weights(dataset_bundle["y_train"], dataset_bundle["num_classes"])
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=search_config["learning_rate"])
    loader = create_data_loader(
        dataset_bundle["x_train"],
        dataset_bundle["y_train"],
        config["batch_size"]
    )

    history = {
        "train_loss": [],
        "train_accuracy": [],
        "val_accuracy": [],
        "val_macro_f1": []
    }

    for _ in range(search_config["epochs"]):
        model.train()
        for features, labels in loader:
            features = features.to(DEVICE)
            labels = labels.to(DEVICE)
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

        # Record metrics
        train_loss = compute_split_loss(model, criterion, dataset_bundle["x_train"], dataset_bundle["y_train"])
        train_accuracy, _, _ = evaluate_model(model, dataset_bundle["x_train"], dataset_bundle["y_train"])
        val_accuracy, val_macro_f1, _ = evaluate_model(model, dataset_bundle["x_val"], dataset_bundle["y_val"])

        history["train_loss"].append(train_loss)
        history["train_accuracy"].append(train_accuracy)
        history["val_accuracy"].append(val_accuracy)
        history["val_macro_f1"].append(val_macro_f1)

    return {
        "model": model,
        "history": history,
        "best_val_accuracy": max(history["val_accuracy"]),
        "best_val_macro_f1": max(history["val_macro_f1"]),
        "final_val_accuracy": history["val_accuracy"][-1],
        "final_val_macro_f1": history["val_macro_f1"][-1],
    }


def run_hyperparameter_search(
    dataset_bundle: Dict[str, Any],
    config: Dict[str, Any]
) -> Tuple[Dict[str, Any], Dict[str, Any], pd.DataFrame]:
    """Select the best configuration according to validation macro F1."""
    search_rows = []
    best_result = None
    best_config = None

    for trial_num, search_config in enumerate(config["hyperparameter_grid"], start=1):
        print(f"Trial {trial_num}: {search_config}")
        set_reproducibility(config["random_seed"] + trial_num)
        result = train_one_model(dataset_bundle, config, search_config)

        row = {
            "trial": trial_num,
            "hidden_neurons": str(search_config["hidden_neurons"]),
            "learning_rate": float(search_config["learning_rate"]),
            "epochs": int(search_config["epochs"]),
            "dropout_rate": float(search_config["dropout_rate"]),
            "activation": config["activation"],
            "best_val_accuracy": float(result["best_val_accuracy"]),
            "best_val_macro_f1": float(result["best_val_macro_f1"]),
            "final_val_accuracy": float(result["final_val_accuracy"]),
            "final_val_macro_f1": float(result["final_val_macro_f1"]),
        }
        search_rows.append(row)

        if best_result is None or result["best_val_macro_f1"] > best_result["best_val_macro_f1"]:
            best_result = result
            best_config = search_config

    return best_config, best_result, pd.DataFrame(search_rows)


def save_plots(
    output_dir: Path,
    search_table: pd.DataFrame,
    best_history: Dict[str, List[float]],
    y_test: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str]
) -> None:
    """Export the figures used by the notebook and report."""
    ensure_directory(output_dir)

    # Hyperparameter search results plot
    label_values = [
        f"{row.hidden_neurons}\\nlr={row.learning_rate}\\ne={row.epochs}\\ndrop={row.dropout_rate}"
        for row in search_table.itertuples(index=False)
    ]

    plt.figure(figsize=(11, 5))
    plt.bar(label_values, search_table["best_val_macro_f1"])
    plt.ylim(0, 1)
    plt.ylabel("Best validation macro F1")
    plt.title("Hyperparameter search results")
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(output_dir / "hyperparameter_validation_accuracy.png", dpi=160, bbox_inches='tight')
    plt.close()

    # Learning curve plot
    epochs = np.arange(1, len(best_history["train_loss"]) + 1)
    plt.figure(figsize=(10, 5))
    plt.plot(epochs, best_history["train_accuracy"], label="Train accuracy", linewidth=2)
    plt.plot(epochs, best_history["val_accuracy"], label="Validation accuracy", linewidth=2)
    plt.plot(epochs, best_history["val_macro_f1"], label="Validation macro F1", linewidth=2)
    plt.xlabel("Epoch")
    plt.ylabel("Score")
    plt.title("Best model learning curve")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(output_dir / "best_model_learning_curve.png", dpi=160, bbox_inches='tight')
    plt.close()

    # Confusion matrix plot
    matrix = confusion_matrix(y_test, y_pred)
    display = ConfusionMatrixDisplay(confusion_matrix=matrix, display_labels=class_names)
    fig, ax = plt.subplots(figsize=(8, 7))
    display.plot(ax=ax, cmap="Blues", colorbar=False)
    plt.title("Test confusion matrix")
    plt.tight_layout()
    plt.savefig(output_dir / "test_confusion_matrix.png", dpi=160, bbox_inches='tight')
    plt.close(fig)


def write_summary_files(
    output_dir: Path,
    dataset_bundle: Dict[str, Any],
    config: Dict[str, Any],
    best_config: Dict[str, Any],
    best_result: Dict[str, Any],
    search_table: pd.DataFrame,
    report: str
) -> None:
    """Save the text and metadata files used by the report."""
    ensure_directory(output_dir)

    # Save search results
    search_table.to_csv(output_dir / "hyperparameter_search_results.csv", index=False)

    # Save classification report
    with open(output_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write(report)

    # Save best hyperparameters
    with open(output_dir / "best_hyperparameters.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "task_requirement": config["task_requirement"],
                "dataset_name": config["dataset_name"],
                "activation": config["activation"],
                "dropout_rate": float(best_config["dropout_rate"]),
                "hidden_neurons": best_config["hidden_neurons"],
                "learning_rate": float(best_config["learning_rate"]),
                "epochs": int(best_config["epochs"]),
            },
            f,
            indent=2,
        )

    # Save dataset split summary
    with open(output_dir / "dataset_split_summary.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "experiment_name": config["experiment_name"],
                "task_requirement": config["task_requirement"],
                "dataset_name": config["dataset_name"],
                "random_seed": config["random_seed"],
                "test_size": config["test_size"],
                "validation_size_inside_train_val": config["validation_size"],
                "train_rows": int(len(dataset_bundle["x_train"])),
                "validation_rows": int(len(dataset_bundle["x_val"])),
                "test_rows": int(len(dataset_bundle["x_test"])),
                "input_features": int(dataset_bundle["input_dim"]),
                "class_names": dataset_bundle["class_names"],
                "split_strategy": dataset_bundle["split_strategy"],
                "best_validation_macro_f1": float(best_result["best_val_macro_f1"]),
            },
            f,
            indent=2,
        )


def zip_outputs(base_dir: Path, experiment_name: str) -> str:
    """Create a zip archive of the generated files inside the outputs directory."""
    archive_base = base_dir / f"{experiment_name}_results"
    archive_path = base_dir / f"{experiment_name}_results.zip"

    if archive_path.exists():
        archive_path.unlink()

    shutil.make_archive(str(archive_base), "zip", base_dir / OUTPUT_DIR_NAME)
    return archive_path.name


def run_experiment(config: Dict[str, Any], base_dir: Path) -> None:
    """Run the end-to-end experiment for one folder."""
    validate_config(config)
    set_reproducibility(config["random_seed"])

    output_dir = base_dir / OUTPUT_DIR_NAME
    ensure_directory(output_dir)

    # Prepare data
    dataset_bundle = prepare_dataset_bundle(config, base_dir)

    # Run hyperparameter search
    best_config, best_result, search_table = run_hyperparameter_search(dataset_bundle, config)

    # Evaluate on test set
    test_accuracy, test_macro_f1, y_pred = evaluate_model(
        best_result["model"],
        dataset_bundle["x_test"],
        dataset_bundle["y_test"],
    )

    # Generate classification report
    report = classification_report(
        dataset_bundle["y_test"],
        y_pred,
        target_names=dataset_bundle["class_names"],
        digits=4,
        zero_division=0,
    )

    # Print results
    print("\\n" + "=" * 50)
    print("Task requirement:")
    print(config["task_requirement"])
    print("\\nBest hyperparameters:")
    print(best_config)
    print(f"\\nTest accuracy: {test_accuracy:.4f}")
    print(f"Test macro F1: {test_macro_f1:.4f}")
    print("\\nClassification report:")
    print(report)
    print("=" * 50 + "\\n")

    # Save results
    write_summary_files(output_dir, dataset_bundle, config, best_config, best_result, search_table, report)
    save_plots(
        output_dir,
        search_table,
        best_result["history"],
        dataset_bundle["y_test"],
        y_pred,
        dataset_bundle["class_names"],
    )

    # Create archive
    archive_name = zip_outputs(base_dir, config["experiment_name"])
    print(f"Saved outputs in: {output_dir}")
    print(f"Created zip archive: {archive_name}")
''',

    "tests/__init__.py": '# Package marker for pytest collection.\n',

    "tests/module_utils.py": '''import importlib.util
from pathlib import Path


def import_experiment():
    """Import the experiment module for testing."""
    module_path = Path(__file__).resolve().parents[1] / "run_car_mlp.py"
    spec = importlib.util.spec_from_file_location("experiment_4_module", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module
''',

    "tests/test_contract.py": '''import unittest

from .module_utils import import_experiment


class ContractTests(unittest.TestCase):
    """Test experiment contract requirements."""
    
    def test_requirement_label(self):
        """Verify the task requirement label."""
        module = import_experiment()
        self.assertEqual(module.get_config()["task_requirement"], "Use a single layer network")
    
    def test_validation_succeeds(self):
        """Verify configuration validation passes."""
        module = import_experiment()
        self.assertTrue(module.validate_experiment_configuration())
''',

    "tests/test_schedule_values.py": '''from .module_utils import import_experiment


def test_learning_rates_and_epochs_are_varied():
    """Verify hyperparameter grid has varied learning rates and epochs."""
    module = import_experiment()
    grid = module.get_config()["hyperparameter_grid"]
    assert len({config["learning_rate"] for config in grid}) == 4
    assert len({config["epochs"] for config in grid}) == 4


def test_output_manifest_contains_classification_report():
    """Verify classification report is in expected outputs."""
    module = import_experiment()
    assert "classification_report.txt" in module.expected_output_files()
''',

    "tests/test_single_layer_shape.py": '''from .module_utils import import_experiment


def test_hidden_neurons_are_empty_in_all_trials():
    """Verify all hyperparameter trials have no hidden neurons."""
    module = import_experiment()
    grid = module.get_config()["hyperparameter_grid"]
    assert all(config["hidden_neurons"] == [] for config in grid)


def test_profile_marks_single_layer_mode():
    """Verify experiment profile indicates single-layer mode."""
    module = import_experiment()
    profile = module.experiment_profile()
    assert profile["force_single_layer"] is True
    assert profile["hidden_layer_counts"] == [0]
'''
}


def create_experiment_directory() -> None:
    """Create the experiment directory with all files."""
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    
    for relative_path, content in FILES.items():
        target = EXPERIMENT_DIR / relative_path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    
    print(f"✓ Prepared {len(FILES)} files in {EXPERIMENT_DIR}")


def install_dependencies() -> None:
    """Install required dependencies if not already available."""
    try:
        import pytest  # noqa: F401
    except ImportError:
        print("Installing pytest...")
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pytest"])


def main() -> None:
    """Main setup function."""
    print("=" * 60)
    print("Experiment 4 Setup: Single Layer Neural Network (Seed 135)")
    print("=" * 60)
    
    create_experiment_directory()
    install_dependencies()
    
    print("\n" + "=" * 60)
    print("Setup complete! Experiment ready to run.")
    print("=" * 60)


if __name__ == "__main__":
    main()
    %cd /content/experiment_4_seed135
    import sys
import torch
import pytest
print(sys.version)
print("torch", torch.__version__)
print("pytest", pytest.__version__)
%run run_car_mlp.py
!pytest tests -q

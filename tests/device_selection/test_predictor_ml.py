# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for the machine learning device selection predictor module."""

from __future__ import annotations

import importlib
import re
from pathlib import Path

import pytest
from mqt.bench import BenchmarkLevel, get_benchmark
from mqt.bench.targets import get_device
from qiskit import QuantumCircuit
from qiskit.qasm2 import dump

from mqt.predictor import qcompile
from mqt.predictor.ml import predict_device_for_figure_of_merit, setup_device_predictor
from mqt.predictor.ml.helper import get_path_training_data
from mqt.predictor.ml.predictor import Predictor


@pytest.fixture
def path_uncompiled_circuits() -> Path:
    """Return the source path."""
    return Path("./test_uncompiled_circuits")


@pytest.fixture
def path_compiled_circuits() -> Path:
    """Return the target path."""
    return Path("./test_compiled_circuits")


@pytest.mark.model_training
@pytest.mark.usefixtures("small_forest_grid")
def test_setup_device_predictor_with_prediction(path_uncompiled_circuits: Path, path_compiled_circuits: Path) -> None:
    """Test the full training pipeline and prediction using a mock device."""
    if not path_uncompiled_circuits.exists():
        path_uncompiled_circuits.mkdir()
    if not path_compiled_circuits.exists():
        path_compiled_circuits.mkdir()

    for i in range(2, 8):
        qc = get_benchmark("ghz", BenchmarkLevel.ALG, i)
        path = path_uncompiled_circuits / f"qc{i}.qasm"
        with path.open("w", encoding="utf-8") as f:
            dump(qc, f)

    device = get_device("ibm_heron_156")

    success = setup_device_predictor(
        devices=[device],
        figure_of_merit="expected_fidelity",
        path_uncompiled_circuits=path_uncompiled_circuits,
        path_compiled_circuits=path_compiled_circuits,
    )
    assert success

    data_path = get_path_training_data() / "training_data_aggregated"
    assert (data_path / "training_data_expected_fidelity.npy").exists()
    assert (data_path / "names_list_expected_fidelity.npy").exists()
    assert (data_path / "scores_list_expected_fidelity.npy").exists()

    test_qc = get_benchmark("ghz", BenchmarkLevel.ALG, 3)
    predicted = predict_device_for_figure_of_merit(test_qc, figure_of_merit="expected_fidelity")

    assert predicted.description == "ibm_heron_156"


def test_remove_files(path_uncompiled_circuits: Path, path_compiled_circuits: Path) -> None:
    """Remove files created during testing."""
    if path_uncompiled_circuits.exists():
        for file in path_uncompiled_circuits.iterdir():
            if file.suffix == ".qasm":
                file.unlink()
        path_uncompiled_circuits.rmdir()

    if path_compiled_circuits.exists():
        for file in path_compiled_circuits.iterdir():
            if file.suffix == ".qasm":
                file.unlink()
        path_compiled_circuits.rmdir()

    data_path = get_path_training_data() / "training_data_aggregated"
    if data_path.exists():
        for file in data_path.iterdir():
            if file.suffix == ".npy":
                file.unlink()


@pytest.mark.model_training
def test_predict_device_for_figure_of_merit_no_suitable_device() -> None:
    """Test the prediction of the device for a given figure of merit with a wrong device name."""
    num_qubits = get_device("ibm_heron_156").num_qubits + 1
    qc = get_benchmark("ghz", BenchmarkLevel.ALG, num_qubits)
    with pytest.raises(
        ValueError, match=re.escape(f"No suitable device found for the given quantum circuit with {num_qubits} qubits.")
    ):
        predict_device_for_figure_of_merit(qc)


def test_get_prepared_training_data_false_input() -> None:
    """Test the retrieval of prepared training data."""
    pred = Predictor(devices=[], figure_of_merit="expected_fidelity")
    with pytest.raises(FileNotFoundError, match=re.escape("Training data not found.")):
        pred._get_prepared_training_data()  # ruff: ignore[private-member-access]


@pytest.mark.parametrize("input_kind", ["circuit", "path", "str"])
def test_qcompile_accepts_unified_qasm_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    input_kind: str,
) -> None:
    """Test that qcompile accepts QuantumCircuit, Path, and str inputs consistently."""
    qc = get_benchmark("ghz", BenchmarkLevel.ALG, 3)
    qasm_file = tmp_path / "ghz_3.qasm"
    with qasm_file.open("w", encoding="utf-8") as f:
        dump(qc, f)

    qc_input: QuantumCircuit | Path | str
    if input_kind == "circuit":
        qc_input = qc
    elif input_kind == "path":
        qc_input = qasm_file
    else:
        qc_input = str(qasm_file)

    fake_device = get_device("ibm_heron_156")
    seen_circuits: list[QuantumCircuit] = []

    def fake_predict(circuit: QuantumCircuit, figure_of_merit: str = "expected_fidelity") -> object:  # ruff: ignore[unused-function-argument]
        seen_circuits.append(circuit)
        return fake_device

    def fake_rl_compile(
        circuit: QuantumCircuit,
        device: object,  # ruff: ignore[unused-function-argument]
        figure_of_merit: str = "expected_fidelity",  # ruff: ignore[unused-function-argument]
        tracer_output_path: object = None,  # ruff: ignore[unused-function-argument]
    ) -> tuple[QuantumCircuit, list[str]]:
        seen_circuits.append(circuit)
        return circuit, ["BasisTranslator"]

    qcompile_module = importlib.import_module("mqt.predictor.qcompile")
    monkeypatch.setattr(qcompile_module, "predict_device_for_figure_of_merit", fake_predict)
    monkeypatch.setattr(qcompile_module, "rl_compile", fake_rl_compile)

    compiled_qc, compilation_info, predicted_device = qcompile(qc_input)

    assert isinstance(compiled_qc, QuantumCircuit)
    assert compilation_info == ["BasisTranslator"]
    assert predicted_device == fake_device
    assert len(seen_circuits) == 2
    assert all(isinstance(c, QuantumCircuit) for c in seen_circuits)


@pytest.mark.parametrize("input_kind", ["circuit", "path", "str"])
def test_predict_device_accepts_unified_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    input_kind: str,
) -> None:
    """Test that predict_device_for_figure_of_merit accepts QuantumCircuit, Path, and str inputs."""
    qc = get_benchmark("ghz", BenchmarkLevel.ALG, 3)
    qasm_file = tmp_path / "ghz_3.qasm"
    with qasm_file.open("w", encoding="utf-8") as f:
        dump(qc, f)

    qc_input: QuantumCircuit | Path | str
    if input_kind == "circuit":
        qc_input = qc
    elif input_kind == "path":
        qc_input = qasm_file
    else:
        qc_input = str(qasm_file)

    monkeypatch.setattr(
        "mqt.predictor.ml.predictor.get_path_trained_model",
        lambda _fom: tmp_path / "non_existent_model.joblib",
    )

    with pytest.raises(FileNotFoundError, match=re.escape("The ML model is not trained yet.")):
        predict_device_for_figure_of_merit(qc_input)

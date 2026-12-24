# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for the utility functions of mqt.predictor."""

from __future__ import annotations

from pathlib import Path

import pytest
from mqt.bench import BenchmarkLevel, get_benchmark
from qiskit import QuantumCircuit
from qiskit.qasm2 import dump

from mqt.predictor.utils import load_circuit


def test_load_circuit_from_quantum_circuit() -> None:
    """Test that load_circuit returns a QuantumCircuit instance unchanged."""
    qc = get_benchmark("ghz", BenchmarkLevel.ALG, 3)
    assert load_circuit(qc) is qc


@pytest.mark.parametrize("as_str", [False, True])
def test_load_circuit_from_qasm_file(tmp_path: Path, as_str: bool) -> None:
    """Test that load_circuit loads a QASM file from both Path and str inputs."""
    qc = get_benchmark("ghz", BenchmarkLevel.ALG, 3)
    qasm_file = tmp_path / "ghz_3.qasm"
    with qasm_file.open("w", encoding="utf-8") as f:
        dump(qc, f)

    qc_input: Path | str = str(qasm_file) if as_str else qasm_file
    loaded = load_circuit(qc_input)

    assert isinstance(loaded, QuantumCircuit)
    assert loaded.num_qubits == qc.num_qubits
    assert loaded.name == "ghz_3"


def test_load_circuit_expands_user_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that load_circuit expands '~' home-directory paths."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    qc = get_benchmark("ghz", BenchmarkLevel.ALG, 3)
    qasm_file = tmp_path / "home_ghz.qasm"
    with qasm_file.open("w", encoding="utf-8") as f:
        dump(qc, f)

    loaded_from_str = load_circuit("~/home_ghz.qasm")
    loaded_from_path = load_circuit(Path("~/home_ghz.qasm"))

    assert loaded_from_str.num_qubits == qc.num_qubits
    assert loaded_from_str.name == "home_ghz"
    assert loaded_from_path.num_qubits == qc.num_qubits
    assert loaded_from_path.name == "home_ghz"


@pytest.mark.parametrize("as_str", [False, True])
def test_load_circuit_file_not_found(tmp_path: Path, as_str: bool) -> None:
    """Test that load_circuit raises FileNotFoundError for a non-existent path."""
    missing = tmp_path / "does_not_exist.qasm"
    qc_input: Path | str = str(missing) if as_str else missing

    with pytest.raises(FileNotFoundError):
        load_circuit(qc_input)


def test_load_circuit_invalid_type() -> None:
    """Test that load_circuit raises TypeError for unsupported input types."""
    with pytest.raises(TypeError):
        load_circuit(123)  # ty: ignore[invalid-argument-type]

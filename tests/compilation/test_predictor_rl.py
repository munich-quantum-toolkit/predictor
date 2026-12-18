# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Tests for the compilation with reinforcement learning."""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from gymnasium.spaces import Dict, Discrete
from mqt.bench import BenchmarkLevel, get_benchmark
from mqt.bench.targets import get_device
from qiskit import QuantumCircuit
from qiskit.circuit.library import CXGate
from qiskit.qasm2 import dump
from qiskit.transpiler import InstructionProperties, Layout, Target, TranspileLayout
from qiskit.transpiler.passes import GatesInBasis

from mqt.predictor.rl import Predictor, rl_compile
from mqt.predictor.rl import predictor as predictor_module
from mqt.predictor.rl import predictorenv as predictorenv_module
from mqt.predictor.rl.actions import (
    CompilationOrigin,
    DeviceIndependentAction,
    PassType,
    get_actions_by_pass_type,
    qiskit_actions,
    register_action,
)
from mqt.predictor.rl.actions import registry as actions_registry_module
from mqt.predictor.rl.helper import create_feature_dict, get_path_trained_model


def test_predictor_env_reset_from_string() -> None:
    """Test the reset function of the predictor environment with a quantum circuit given as a string as input."""
    device = get_device("ibm_heron_156")
    predictor = Predictor(figure_of_merit="expected_fidelity", device=device)
    qasm_path = Path("test.qasm")
    qc = get_benchmark("dj", BenchmarkLevel.ALG, 3)
    with qasm_path.open("w", encoding="utf-8") as f:
        dump(qc, f)
    assert predictor.env.reset(qc=qasm_path)[0] == create_feature_dict(qc)


@pytest.mark.parametrize(("device_name", "num_qubit_values"), [("quantinuum_h2_56", 128), ("ibm_heron_156", 157)])
def test_predictor_env_observation_space_covers_device(device_name: str, num_qubit_values: int) -> None:
    """Test device-width observations while preserving the encoding for smaller devices."""
    device = get_device(device_name)
    env = predictorenv_module.PredictorEnv(device=device)
    qc = QuantumCircuit(device.num_qubits)
    qc.h(0)
    qc.cx(0, 1)

    observation, _ = env.reset(qc=qc)

    assert env.observation_space.contains(observation)
    assert isinstance(env.observation_space, Dict)
    num_qubits_space = env.observation_space["num_qubits"]
    assert isinstance(num_qubits_space, Discrete)
    assert num_qubits_space.n == num_qubit_values


def test_predictor_env_esp_error() -> None:
    """Test the predictor environment with ESP as figure of merit and missing calibration data."""
    device = get_device("quantinuum_h2_56")
    with pytest.raises(
        ValueError, match=re.escape("Missing calibration data for ESP calculation on quantinuum_h2_56.")
    ):
        Predictor(figure_of_merit="estimated_success_probability", device=device)


def test_predictor_env_hellinger_error() -> None:
    """Test the predictor environment with the Estimated Hellinger Distance as figure of merit and a missing model."""
    device = get_device("ibm_heron_156")
    with pytest.raises(
        ValueError, match=re.escape("Missing trained model for Hellinger distance estimates on ibm_heron_156.")
    ):
        Predictor(figure_of_merit="estimated_hellinger_distance", device=device)


@pytest.mark.model_training
def test_qcompile_with_newly_trained_models(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test the qcompile function with a newly trained model.

    Important: Those trained models are used in later tests and must not be deleted.
    To test ESP as well, training must be done with a device that provides all relevant information (i.e. T1, T2 and gate times).
    """
    figure_of_merit = "expected_fidelity"
    device = get_device("ibm_heron_156")
    qc = get_benchmark("ghz", BenchmarkLevel.ALG, 3)

    model_name = "model_" + figure_of_merit + "_" + device.description
    model_path = Path(get_path_trained_model() / (model_name + ".zip"))
    if not model_path.exists():
        with pytest.raises(
            FileNotFoundError,
            match=re.escape(
                "The RL model 'model_expected_fidelity_ibm_heron_156' is not trained yet. Please train the model before using it."
            ),
        ):
            rl_compile(qc, device=device, figure_of_merit=figure_of_merit)

    predictor = Predictor(figure_of_merit=figure_of_merit, device=device)
    # PPO completes the whole rollout even if learn() requests fewer steps.
    steps = 512
    monkeypatch.setattr(predictor_module, "PPO_ROLLOUT_STEPS", steps)
    predictor.train_model(timesteps=steps, seed=0, verbose=0)
    assert predictor_module.load_model(model_name).num_timesteps == steps

    qc_compiled, compilation_information = rl_compile(qc, device=device, figure_of_merit=figure_of_merit)

    check_nat_gates = GatesInBasis(basis_gates=device.operation_names)
    check_nat_gates(qc_compiled)
    only_nat_gates = check_nat_gates.property_set["all_gates_in_basis"]

    assert qc_compiled.layout is not None
    assert compilation_information is not None
    assert only_nat_gates, "Circuit should only contain native gates but was not detected as such"


def test_qcompile_with_false_input() -> None:
    """Test the qcompile function with false input."""
    qc = get_benchmark("dj", BenchmarkLevel.ALG, 5)
    with pytest.raises(ValueError, match=re.escape("figure_of_merit must not be None if predictor_singleton is None.")):
        rl_compile(qc, device=get_device("quantinuum_h2_56"), figure_of_merit=None)
    with pytest.raises(ValueError, match=re.escape("device must not be None if predictor_singleton is None.")):
        rl_compile(qc, device=None, figure_of_merit="expected_fidelity")


def test_warning_for_unidirectional_device() -> None:
    """Test the warning for a unidirectional device."""
    target = Target()
    target.add_instruction(CXGate(), {(0, 1): InstructionProperties()})
    target.description = "uni-directional device"

    msg = "The connectivity of the device 'uni-directional device' is uni-directional and MQT Predictor might return a compiled circuit that assumes bi-directionality."
    with pytest.warns(UserWarning, match=re.escape(msg)):
        Predictor(figure_of_merit="expected_fidelity", device=target)


def test_predictor_env_truncates_at_max_steps() -> None:
    """Test that the environment truncates episodes that hit the step limit."""
    device = get_device("ibm_heron_156")
    env = predictorenv_module.PredictorEnv(device=device, max_steps=1)
    qc = QuantumCircuit(1)
    qc.h(0)
    env.reset(qc)

    _, reward_val, terminated, truncated, info = env.step(env.actions_opt_indices[0])

    assert reward_val == 0
    assert not terminated
    assert truncated
    assert info["truncation_reason"] == "max_steps_exceeded"


def test_predictor_env_actions_after_layout_with_non_native_unrouted_circuit() -> None:
    """Test valid actions for a laid-out circuit that still needs synthesis and routing."""
    device = get_device("ibm_heron_156")
    env = predictorenv_module.PredictorEnv(device=device)
    qc = QuantumCircuit(3)
    qc.h(0)
    qc.cx(0, 2)
    env.reset(qc)

    env.layout = TranspileLayout(
        initial_layout=Layout({qubit: index for index, qubit in enumerate(qc.qubits)}),
        input_qubit_mapping={qubit: index for index, qubit in enumerate(qc.qubits)},
        final_layout=None,
        _output_qubit_list=qc.qubits,
        _input_qubit_count=qc.num_qubits,
    )

    valid_actions = env.determine_valid_actions_for_state()

    assert set(env.actions_synthesis_indices).issubset(valid_actions)
    assert set(env.actions_routing_indices).issubset(valid_actions)
    assert set(env.actions_opt_indices).issubset(valid_actions)
    assert env.action_terminate_index not in valid_actions


def test_predictor_env_qiskit_routing_updates_final_layout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test that Qiskit routing actions update the tracked final layout."""
    device = get_device("ibm_heron_156")
    env = predictorenv_module.PredictorEnv(device=device)
    qc = QuantumCircuit(2)
    qc.cx(0, 1)
    env.reset(qc)

    initial_layout = Layout({qubit: index for index, qubit in enumerate(qc.qubits)})
    final_layout = Layout({qc.qubits[0]: 1, qc.qubits[1]: 0})
    env.layout = TranspileLayout(
        initial_layout=initial_layout,
        input_qubit_mapping={qubit: index for index, qubit in enumerate(qc.qubits)},
        final_layout=None,
        _output_qubit_list=qc.qubits,
        _input_qubit_count=qc.num_qubits,
    )

    class FakePassManager:
        """Minimal PassManager replacement that exposes a final layout."""

        def __init__(self, _passes: object) -> None:
            self.property_set = {"final_layout": final_layout}

        def run(self, circuit: QuantumCircuit) -> QuantumCircuit:
            return circuit

    monkeypatch.setattr(qiskit_actions, "PassManager", FakePassManager)
    action = DeviceIndependentAction(
        name="SyntheticQiskitRouting",
        pass_type=PassType.ROUTING,
        transpile_pass=[],
        origin=CompilationOrigin.QISKIT,
    )
    routing_action_index = next(iter(env.actions_routing_indices))
    env.action_set[routing_action_index] = action
    altered_qc = env.apply_action(action_index=routing_action_index)

    assert altered_qc is env.state
    assert env.layout.final_layout is final_layout


def test_register_action(monkeypatch: pytest.MonkeyPatch) -> None:
    """Test the register_action function."""
    actions_registry = vars(actions_registry_module)
    monkeypatch.setitem(actions_registry, "_ACTIONS", actions_registry["_ACTIONS"].copy())
    action = DeviceIndependentAction(
        name="test_action", pass_type=PassType.OPT, transpile_pass=[], origin=CompilationOrigin.QISKIT
    )
    assert action not in get_actions_by_pass_type()[PassType.OPT]
    register_action(action)
    assert action in get_actions_by_pass_type()[PassType.OPT]

    with pytest.raises(ValueError, match=re.escape("Action with name test_action already registered.")):
        register_action(action)


@pytest.mark.model_training
def test_qcompile_generates_trace_file(tmp_path: Path) -> None:
    """Test that rl_compile correctly generates a trace JSON file when tracing is enabled."""
    figure_of_merit = "expected_fidelity"
    device = get_device("ibm_heron_156")

    # Trace a circuit that the model-training test already compiled successfully.
    qc = get_benchmark("ghz", BenchmarkLevel.ALG, 3)

    qc_compiled, compilation_information = rl_compile(
        qc, device=device, figure_of_merit=figure_of_merit, tracer_output_path=tmp_path
    )

    assert qc_compiled is not None
    assert compilation_information is not None

    generated_json_files = list(tmp_path.glob("*.json"))
    assert len(generated_json_files) == 1, f"Expected exactly 1 trace JSON file, but found {len(generated_json_files)}."

    trace_file = generated_json_files[0]
    assert trace_file.exists()
    assert trace_file.is_file()


@pytest.mark.parametrize("input_kind", ["circuit", "path", "str"])
def test_predictor_env_reset_unified_inputs(tmp_path: Path, input_kind: str) -> None:
    """Test that PredictorEnv.reset accepts QuantumCircuit, Path, and str inputs."""
    device = get_device("ibm_heron_156")
    env = predictorenv_module.PredictorEnv(device=device)
    qc = get_benchmark("dj", BenchmarkLevel.ALG, 3)
    qasm_file = tmp_path / "dj_3.qasm"
    with qasm_file.open("w", encoding="utf-8") as f:
        dump(qc, f)

    if input_kind == "circuit":
        obs, _ = env.reset(qc=qc)
        assert not env.filename
    elif input_kind == "path":
        obs, _ = env.reset(qc=qasm_file)
        assert env.filename == str(qasm_file)
    else:
        obs, _ = env.reset(qc=str(qasm_file))
        assert env.filename == str(qasm_file)

    assert obs == create_feature_dict(qc)


@pytest.mark.parametrize("input_kind", ["circuit", "path", "str"])
def test_rl_compile_accepts_unified_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    input_kind: str,
) -> None:
    """Test that rl_compile accepts QuantumCircuit, Path, and str inputs consistently."""
    device = get_device("ibm_heron_156")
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

    seen_circuits: list[QuantumCircuit] = []

    def fake_compile_as_predicted(
        _self: Predictor,
        circuit: QuantumCircuit,
        tracer_output_path: str | Path | None = None,  # ruff: ignore[unused-function-argument]
    ) -> tuple[QuantumCircuit, list[str]]:
        seen_circuits.append(circuit)
        return circuit, ["BasisTranslator"]

    monkeypatch.setattr(Predictor, "compile_as_predicted", fake_compile_as_predicted)

    compiled_qc, compilation_info = rl_compile(qc_input, device=device, figure_of_merit="expected_fidelity")

    assert isinstance(compiled_qc, QuantumCircuit)
    assert compilation_info == ["BasisTranslator"]
    assert len(seen_circuits) == 1
    assert isinstance(seen_circuits[0], QuantumCircuit)


@pytest.mark.parametrize("input_kind", ["circuit", "path", "str"])
def test_compile_as_predicted_accepts_unified_inputs(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    input_kind: str,
) -> None:
    """Test that Predictor.compile_as_predicted accepts QuantumCircuit, Path, and str inputs."""
    device = get_device("ibm_heron_156")
    predictor = Predictor(figure_of_merit="expected_fidelity", device=device)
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

    monkeypatch.setattr("mqt.predictor.rl.predictor.get_path_trained_model", lambda: tmp_path)

    with pytest.raises(FileNotFoundError, match=re.escape("is not trained yet.")):
        predictor.compile_as_predicted(qc_input)


def test_predictor_env_reset_invalid_type() -> None:
    """Test that PredictorEnv.reset raises TypeError for unsupported input types."""
    device = get_device("ibm_heron_156")
    env = predictorenv_module.PredictorEnv(device=device)

    with pytest.raises(TypeError):
        env.reset(qc=123)  # ty: ignore[invalid-argument-type]

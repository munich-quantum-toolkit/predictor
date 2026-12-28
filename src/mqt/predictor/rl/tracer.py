# Copyright (c) 2023 - 2026 Chair for Design Automation, TUM
# Copyright (c) 2025 - 2026 Munich Quantum Software Company GmbH
# All rights reserved.
#
# SPDX-License-Identifier: MIT
#
# Licensed under the MIT License

"""Visualization module for recording and exporting the RL compilation process."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

from qiskit import qasm3

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    from numpy.typing import NDArray
    from qiskit import QuantumCircuit
    from qiskit.transpiler import InstructionProperties, Target


@dataclass
class TopologyEdge:
    """Represents a topology edge between two qubits.

    Attributes:
        control: The control qubit index.
        target: The target qubit index.
    """

    control: int
    target: int


@dataclass
class GateCalibration:
    """Calibration data for a specific gate on a specific set of qubits.

    Attributes:
        qubits: The qubits that the calibration data applies to.
        duration: The instructions execution duration (in seconds) on the specified set of qubits.
        error: The average error rate for the instruction on the specified set of qubits.
    """

    qubits: list[int]
    duration: float | None
    error: float | None


@dataclass
class DeviceMetadata:
    """Metadata containing information about the target quantum device for compilation.

    Attributes:
        name: The name of the quantum device.
        device_qubits: The number of qubits available on the device.
        native_gates: A list of gates native to this device.
        topology: A list of TopologyEdge objects representing the topology of the device.
        calibration_data: The calibration data for this device per native instruction.
    """

    name: str
    device_qubits: int
    native_gates: list[str]
    topology: list[TopologyEdge]
    calibration_data: dict[str, list[GateCalibration]]


@dataclass
class FigureOfMeritMetric:
    """Represents a Figure of Merit metric value.

    Attributes:
        value: The figure-of-merit value.
        kind: The used calculation method of the value, "exact" or "approx".
    """

    value: float
    kind: str


@dataclass
class FigureOfMeritMetrics:
    """Data containing information about various figures of merit.

    Attributes:
        expected_fidelity: The expected fidelity value of the circuit.
        critical_depth: The critical depth of the circuit.
        estimated_hellinger_distance: The hellinger distance of the circuit, if available.
        estimated_success_probability: The success probability of the circuit, if available.
    """

    expected_fidelity: FigureOfMeritMetric
    critical_depth: FigureOfMeritMetric
    estimated_hellinger_distance: FigureOfMeritMetric | None
    estimated_success_probability: FigureOfMeritMetric | None


@dataclass
class CompilationStep:
    """A snapshot of the circuit state and environment metrics at a single timestep.

    Attributes:
        step_index: The current step number in the reinforcement learning episode.
        action_name: The string representation of the compilation pass applied (e.g., 'OptimizeCliffords').
        action_type: The type of the compilation pass applied (e.g., 'Optimization').
        action_duration: The time it took to apply the compilation pass.
        reward: The calculated reward value for applying this specific action.
        current_depth: The depth of the quantum circuit after the action was applied.
        num_qubits: The number of qubits in the circuit.
        gates_per_operation: The number of gates per operation occurring in the circuit.
        total_gates: The total number of gates included in the circuit.
        figures_of_merit: The figure of merit values for the current circuit.
        synthesized: Whether the circuit has already been synthesized.
        laid_out: Whether the circuit has already been laid out.
        routed: Whether the circuit has already been routed.
        is_terminal: A flag indicating if the compilation process has concluded.
        circuit_qasm3: The structural representation of the circuit in OpenQASM 3.0 format.
        program_communication: The program communication value for the current circuit.
        raw_critical_depth: The raw critical depth of the circuit.
        entanglement_ratio: The entanglement ratio for the current circuit.
        parallelism: The parallelism value for the current circuit.
        liveness: The liveness value for the current circuit.
    """

    step_index: int
    action_name: str
    action_type: str
    action_duration: float
    reward: float
    current_depth: int
    num_qubits: int
    gates_per_operation: dict[str, int]
    total_gates: int
    figures_of_merit: FigureOfMeritMetrics
    synthesized: bool
    laid_out: bool
    routed: bool
    is_terminal: bool
    circuit_qasm3: str
    program_communication: float
    raw_critical_depth: float
    entanglement_ratio: float
    parallelism: float
    liveness: float


@dataclass
class CompilationTracer:
    """Aggregates compilation steps and metadata for export to a JSON file.

    This class acts as an in-memory buffer during the reinforcement learning compilation
    process. It tracks the physical transformations of the circuit and exports the
    entire episode as a structured JSON file upon termination.

    Attributes:
        circuit_name: The name of the circuit being compiled.
        figure_of_merit: The chosen figure of merit for this compilation.
        mdp_policy: The MDP transition policy.
        device: The target device metadata.
        schema_version: The version of this schema. Upgrade in case of schema changes to maintain compatibility with tracer frontend.
        timestamp: A timestamp indicating start of the compilation.
        steps: An ordered list of CompilationStep snapshots.
        total_duration: The total time spent compiling the circuit (sum of all action durations).
    """

    circuit_name: str
    figure_of_merit: str
    mdp_policy: str
    device: DeviceMetadata
    schema_version: str = "1.0.0"
    timestamp: float = field(default_factory=time.time)
    total_duration: float = 0.0
    steps: list[CompilationStep] = field(default_factory=list)

    @classmethod
    def from_initial_state(
        cls,
        device: Target,
        circuit_name: str,
        figure_of_merit: str,
        mdp_policy: str,
    ) -> CompilationTracer:
        """Alternative constructor to build the tracer more conveniently from the environment's initial state.

        Args:
            device: The target device for which compilation is performed.
            circuit_name: The name of the circuit being compiled.
            figure_of_merit: The chosen figure of merit for this compilation.
            mdp_policy: The MDP transition policy.
        """
        device_meta = cls._extract_device_metadata(device)
        return cls(
            circuit_name=circuit_name, figure_of_merit=figure_of_merit, mdp_policy=mdp_policy, device=device_meta
        )

    def record_step(
        self,
        step_index: int,
        action_name: str,
        action_type: str,
        action_duration: float,
        reward: float,
        current_qc: QuantumCircuit,
        figures_of_merit: FigureOfMeritMetrics,
        features: Mapping[str, int | NDArray[np.float32]],
        synthesized: bool,
        laid_out: bool,
        routed: bool,
        done: bool,
    ) -> None:
        """Records a single compilation action and the resulting circuit state.

        Args:
            step_index: The current step number in the environment.
            action_name: The name of the compilation pass that was just applied.
            action_type: The type of the compilation pass that was just applied.
            action_duration: The time it took to apply the compilation pass.
            reward: The calculated reward for the applied pass.
            current_qc: The current Qiskit QuantumCircuit object after the pass.
            figures_of_merit: The available figures of merit for the current circuit.
            features: The quantum circuit's feature vector used by the RL agent.
            synthesized: Whether the circuit has already been synthesized.
            laid_out: Whether the circuit has already been laid out.
            routed: Whether the circuit has already been routed.
            done: Boolean indicating if this is the final step of the compilation.
        """
        present_ops_dict: dict[str, int] = {
            str(gate_name): int(count)
            for gate_name, count in current_qc.count_ops().items()
            if str(gate_name) != "barrier"
        }
        total_gates = sum(present_ops_dict.values())

        try:
            qasm_string = qasm3.dumps(current_qc)
        except Exception as e:  # ruff:ignore[catch-exception-or-base-exception]
            qasm_string = f"QASM 3 export failed: {e}"

        # Carry over previous values (if available) for unavailable metrics to prevent chart drops in FlowViz or other visualization tools
        if self.steps:
            prev_foms = self.steps[-1].figures_of_merit

            if figures_of_merit.expected_fidelity.kind == "unavailable":
                figures_of_merit.expected_fidelity.value = prev_foms.expected_fidelity.value

            if figures_of_merit.critical_depth.kind == "unavailable":
                figures_of_merit.critical_depth.value = prev_foms.critical_depth.value

            if (
                figures_of_merit.estimated_success_probability is not None
                and figures_of_merit.estimated_success_probability.kind == "unavailable"
                and prev_foms.estimated_success_probability is not None
            ):
                figures_of_merit.estimated_success_probability.value = prev_foms.estimated_success_probability.value

            if (
                figures_of_merit.estimated_hellinger_distance is not None
                and figures_of_merit.estimated_hellinger_distance.kind == "unavailable"
                and prev_foms.estimated_hellinger_distance is not None
            ):
                figures_of_merit.estimated_hellinger_distance.value = prev_foms.estimated_hellinger_distance.value

        new_step = CompilationStep(
            step_index=step_index,
            action_name=action_name,
            action_type=action_type,
            action_duration=action_duration,
            reward=round(reward, 6),
            current_depth=current_qc.depth(),
            num_qubits=current_qc.num_qubits,
            gates_per_operation=present_ops_dict,
            total_gates=total_gates,
            figures_of_merit=figures_of_merit,
            is_terminal=done,
            circuit_qasm3=qasm_string,
            program_communication=self._extract_float(features["program_communication"]),
            raw_critical_depth=self._extract_float(features["critical_depth"]),
            entanglement_ratio=self._extract_float(features["entanglement_ratio"]),
            parallelism=self._extract_float(features["parallelism"]),
            liveness=self._extract_float(features["liveness"]),
            synthesized=synthesized,
            laid_out=laid_out,
            routed=routed,
        )
        self.steps.append(new_step)

        if done:
            self.total_duration = sum(step.action_duration for step in self.steps)

    def save_to_json(self, filepath: str | Path) -> None:
        """Serializes the metadata and all recorded steps to a JSON file.

        Args:
            filepath: The destination path or filename for the output JSON file.
        """
        path = Path(filepath)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="utf-8") as f:
            json.dump(asdict(self), f, indent=4)

    @staticmethod
    def _extract_device_metadata(device: Target) -> DeviceMetadata:
        """Internal helper to extract topology and calibration data from the device."""
        native_gates = list(device.operation_names)
        cmap = device.build_coupling_map()
        topology = [TopologyEdge(control=c, target=t) for c, t in cmap] if cmap is not None else []
        calibration_data: dict[str, list[GateCalibration]] = {}

        for gate_name in native_gates:
            gate_calibrations = []
            props: InstructionProperties
            qubit_tuples: tuple[int, ...]

            for qubit_tuples, props in device[gate_name].items():
                if qubit_tuples is None or props is None:
                    continue

                gate_calibrations.append(
                    GateCalibration(qubits=list(qubit_tuples), duration=props.duration, error=props.error)
                )

            calibration_data[gate_name] = gate_calibrations

        return DeviceMetadata(
            name=device.description,
            device_qubits=device.num_qubits,
            native_gates=native_gates,
            topology=topology,
            calibration_data=calibration_data,
        )

    @staticmethod
    def _extract_float(val: int | NDArray[np.float32]) -> float:
        """Safely extracts a float from a scalar or a 1D NumPy array to satisfy linter requirements."""
        if isinstance(val, int):
            return float(val)
        return float(val.item())

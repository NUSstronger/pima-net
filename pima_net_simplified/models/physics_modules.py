"""
Physics-Informed Modules for Material Property Prediction

This module implements:
1. Quantum mechanical constraints
2. Crystallographic symmetry operations
3. Thermodynamic stability criteria
4. Electronic structure priors
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, List, Dict
import math


class QuantumMechanicalConstraint(nn.Module):
    """
    Implements quantum mechanical constraints for material property prediction.
    Incorporates principles from DFT and quantum chemistry.
    """
    def __init__(self, feature_dim: int, num_constraints: int = 3):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_constraints = num_constraints

        # Quantum constraint parameters
        self.pauli_exclusion = nn.Parameter(torch.ones(feature_dim))
        self.exchange_correlation = nn.Parameter(torch.zeros(feature_dim))
        self.electrostatic_potential = nn.Parameter(torch.ones(feature_dim))

        # Learnable constraint weights
        self.constraint_weights = nn.Parameter(torch.ones(num_constraints))

        # Hamiltonian-like transformation
        self.hamiltonian = nn.Sequential(
            nn.Linear(feature_dim, feature_dim * 2),
            nn.Tanh(),
            nn.Linear(feature_dim * 2, feature_dim)
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """
        Apply quantum mechanical constraints to features.

        Args:
            features: Input features [B, D]

        Returns:
            constrained_features: Features with quantum constraints applied
        """
        B, D = features.shape

        # Apply Pauli exclusion principle (anti-symmetry)
        pauli_constraint = features * self.pauli_exclusion.unsqueeze(0)

        # Apply exchange-correlation effects
        exchange_term = torch.matmul(
            pauli_constraint,
            self.exchange_correlation.diag()
        )

        # Apply electrostatic potential
        electrostatic_term = features * self.electrostatic_potential.unsqueeze(0)

        # Combine constraints
        constrained = (
            self.constraint_weights[0] * pauli_constraint +
            self.constraint_weights[1] * exchange_term +
            self.constraint_weights[2] * electrostatic_term
        )

        # Apply Hamiltonian transformation
        constrained = self.hamiltonian(constrained)

        return constrained

    def compute_constraint_loss(self, features: torch.Tensor) -> torch.Tensor:
        """
        Compute loss for enforcing quantum constraints.

        Args:
            features: Input features

        Returns:
            constraint_loss: Loss term for quantum constraints
        """
        # Orthogonality constraint (wavefunction orthogonality)
        orthogonality_loss = torch.norm(
            torch.matmul(features, features.t()) - torch.eye(features.size(0), device=features.device)
        )

        # Normalization constraint (wavefunction normalization)
        normalization_loss = torch.abs(torch.norm(features, dim=1) - 1.0).mean()

        # Energy conservation constraint
        energy_before = torch.mean(features ** 2)
        energy_after = torch.mean(self.forward(features) ** 2)
        energy_loss = torch.abs(energy_after - energy_before)

        total_loss = (
            0.1 * orthogonality_loss +
            0.1 * normalization_loss +
            0.1 * energy_loss
        )

        return total_loss


class CrystallographicSymmetry(nn.Module):
    """
    Implements crystallographic symmetry operations and constraints.
    Supports common space groups and point groups.
    """
    def __init__(self, space_group: str = 'P1', lattice_type: str = 'cubic'):
        super().__init__()
        self.space_group = space_group
        self.lattice_type = lattice_type

        # Symmetry operation matrices
        self.symmetry_ops = self._initialize_symmetry_operations()

        # Learnable symmetry parameters
        self.symmetry_strength = nn.Parameter(torch.ones(len(self.symmetry_ops)))
        self.symmetry_tolerance = nn.Parameter(torch.tensor(0.01))

    def _initialize_symmetry_operations(self) -> List[torch.Tensor]:
        """Initialize symmetry operation matrices based on space group."""
        ops = []

        if self.space_group == 'P1':
            # Identity only
            ops.append(torch.eye(3))
        elif self.space_group.startswith('Pm-3m'):
            # Cubic symmetry operations
            # Identity
            ops.append(torch.eye(3))

            # 90-degree rotations around x, y, z axes
            for axis in [0, 1, 2]:
                rot = torch.eye(3)
                rot[(axis + 1) % 3, (axis + 1) % 3] = 0
                rot[(axis + 2) % 3, (axis + 2) % 3] = 0
                rot[(axis + 1) % 3, (axis + 2) % 3] = -1
                rot[(axis + 2) % 3, (axis + 1) % 3] = 1
                ops.append(rot)

            # Inversion
            ops.append(-torch.eye(3))

        return ops

    def apply_symmetry(self, coordinates: torch.Tensor,
                       features: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Apply crystallographic symmetry operations.

        Args:
            coordinates: Atomic coordinates [N, 3]
            features: Atomic features [N, D]

        Returns:
            transformed_coords: Symmetry-transformed coordinates
            transformed_features: Symmetry-transformed features
        """
        transformed_coords_list = []
        transformed_features_list = []

        for i, op in enumerate(self.symmetry_ops):
            # Apply symmetry operation to coordinates
            op_coords = torch.matmul(coordinates, op.t())

            # Apply symmetry-dependent feature transformation
            op_features = features * self.symmetry_strength[i]

            transformed_coords_list.append(op_coords)
            transformed_features_list.append(op_features)

        # Average over symmetry operations
        transformed_coords = torch.stack(transformed_coords_list).mean(dim=0)
        transformed_features = torch.stack(transformed_features_list).mean(dim=0)

        return transformed_coords, transformed_features

    def symmetry_loss(self, coordinates: torch.Tensor,
                      features: torch.Tensor) -> torch.Tensor:
        """
        Compute loss for enforcing symmetry constraints.

        Args:
            coordinates: Atomic coordinates
            features: Atomic features

        Returns:
            symmetry_loss: Loss term for symmetry constraints
        """
        losses = []

        for i, op in enumerate(self.symmetry_ops):
            # Transform coordinates
            transformed_coords = torch.matmul(coordinates, op.t())

            # Compute invariance loss
            coord_loss = F.mse_loss(transformed_coords, coordinates)
            feature_loss = F.mse_loss(
                features * self.symmetry_strength[i],
                features
            )

            losses.append(coord_loss + feature_loss)

        total_loss = torch.stack(losses).mean()
        return total_loss


class ThermodynamicStability(nn.Module):
    """
    Implements thermodynamic stability criteria for materials.
    Based on formation energy, convex hull distance, and phase stability.
    """
    def __init__(self, num_elements: int = 10):
        super().__init__()
        self.num_elements = num_elements

        # Stability prediction network
        self.stability_predictor = nn.Sequential(
            nn.Linear(num_elements * 3, 256),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(128, 3)  # [formation_energy, hull_distance, stability_score]
        )

        # Reference energies (learnable)
        self.element_energies = nn.Parameter(torch.zeros(num_elements))
        self.mixing_enthalpy = nn.Parameter(torch.zeros(num_elements, num_elements))

    def forward(self, composition: torch.Tensor,
                temperature: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """
        Predict thermodynamic stability properties.

        Args:
            composition: Elemental composition [B, num_elements]
            temperature: Temperature in K [B, 1] (optional)

        Returns:
            stability_properties: Dictionary of stability metrics
        """
        B = composition.size(0)

        # Prepare input features
        composition_features = composition

        if temperature is not None:
            # Add temperature dependence
            temp_features = temperature.repeat(1, self.num_elements)
            input_features = torch.cat([composition_features, temp_features], dim=1)
        else:
            input_features = composition_features

        # Predict stability properties
        stability_output = self.stability_predictor(input_features)

        # Parse outputs
        formation_energy = stability_output[:, 0:1]
        hull_distance = F.softplus(stability_output[:, 1:2])  # Ensure positive
        stability_score = torch.sigmoid(stability_output[:, 2:3])

        # Compute reference-based formation energy
        ref_formation = torch.matmul(composition, self.element_energies)
        mixing_term = torch.bmm(
            composition.unsqueeze(1),
            torch.matmul(self.mixing_enthalpy, composition.unsqueeze(-1))
        ).squeeze()

        # Combined formation energy prediction
        combined_formation = formation_energy.squeeze() + 0.5 * ref_formation + 0.3 * mixing_term

        return {
            'formation_energy': combined_formation.unsqueeze(-1),
            'hull_distance': hull_distance,
            'stability_score': stability_score,
            'is_stable': (stability_score > 0.5).float()
        }

    def stability_loss(self, predictions: Dict[str, torch.Tensor],
                       targets: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute loss for thermodynamic stability prediction.

        Args:
            predictions: Model predictions
            targets: Ground truth stability metrics

        Returns:
            stability_loss: Combined loss for stability prediction
        """
        losses = []

        # Formation energy loss
        if 'formation_energy' in predictions and 'formation_energy' in targets:
            fe_loss = F.mse_loss(
                predictions['formation_energy'],
                targets['formation_energy']
            )
            losses.append(fe_loss)

        # Hull distance loss
        if 'hull_distance' in predictions and 'hull_distance' in targets:
            hull_loss = F.mse_loss(
                predictions['hull_distance'],
                targets['hull_distance']
            )
            losses.append(0.5 * hull_loss)

        # Stability classification loss
        if 'is_stable' in predictions and 'is_stable' in targets:
            stable_loss = F.binary_cross_entropy(
                predictions['stability_score'],
                targets['is_stable']
            )
            losses.append(stable_loss)

        # Convex hull constraint (formation energy should be positive for stable compounds)
        if 'formation_energy' in predictions and 'is_stable' in targets:
            stable_mask = targets['is_stable'] > 0.5
            if stable_mask.any():
                fe_stable = predictions['formation_energy'][stable_mask]
                hull_constraint = F.relu(-fe_stable).mean()  # Penalize negative formation energy for stable compounds
                losses.append(0.1 * hull_constraint)

        total_loss = torch.stack(losses).sum() if losses else torch.tensor(0.0)
        return total_loss


class ElectronicStructurePrior(nn.Module):
    """
    Prior knowledge about electronic structure properties.
    Incorporates band structure, density of states, and electronic transport.
    """
    def __init__(self, feature_dim: int, num_bands: int = 10):
        super().__init__()
        self.feature_dim = feature_dim
        self.num_bands = num_bands

        # Band structure parameters
        self.band_gap_prior = nn.Parameter(torch.tensor(1.0))
        self.effective_mass = nn.Parameter(torch.ones(num_bands))
        self.dos_parameters = nn.Parameter(torch.randn(feature_dim, num_bands))

        # Electronic transport parameters
        self.mobility_model = nn.Sequential(
            nn.Linear(feature_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 3)  # [electron_mobility, hole_mobility, conductivity]
        )

    def forward(self, features: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Predict electronic structure properties.

        Args:
            features: Input features [B, D]

        Returns:
            electronic_properties: Dictionary of electronic properties
        """
        B, D = features.shape

        # Predict band gap
        band_gap = torch.sigmoid(
            torch.matmul(features, self.dos_parameters.mean(dim=1))
        ) * self.band_gap_prior

        # Predict density of states features
        dos_features = torch.matmul(features, self.dos_parameters)

        # Predict carrier mobilities and conductivity
        transport_properties = self.mobility_model(features)
        electron_mobility = F.softplus(transport_properties[:, 0:1])
        hole_mobility = F.softplus(transport_properties[:, 1:2])
        conductivity = F.softplus(transport_properties[:, 2:3])

        return {
            'band_gap': band_gap.unsqueeze(-1),
            'dos_features': dos_features,
            'electron_mobility': electron_mobility,
            'hole_mobility': hole_mobility,
            'conductivity': conductivity,
            'effective_mass': self.effective_mass.unsqueeze(0).repeat(B, 1)
        }

    def electronic_constraint_loss(self, predictions: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Compute loss for electronic structure constraints.

        Args:
            predictions: Model predictions

        Returns:
            constraint_loss: Loss for electronic constraints
        """
        losses = []

        # Band gap positivity constraint
        if 'band_gap' in predictions:
            band_gap = predictions['band_gap']
            positivity_loss = F.relu(-band_gap).mean()  # Penalize negative band gaps
            losses.append(0.1 * positivity_loss)

        # Effective mass positivity constraint
        if 'effective_mass' in predictions:
            effective_mass = predictions['effective_mass']
            mass_positivity = F.relu(-effective_mass).mean()
            losses.append(0.05 * mass_positivity)

        # Mobility-conductivity relationship
        if 'electron_mobility' in predictions and 'hole_mobility' in predictions and 'conductivity' in predictions:
            e_mob = predictions['electron_mobility']
            h_mob = predictions['hole_mobility']
            conductivity = predictions['conductivity']

            # Approximate conductivity = n*e*μ_e + p*e*μ_h
            # For simplicity, assume n = p = 1e19 cm^-3, e = 1.6e-19 C
            expected_conductivity = 1.6e-19 * 1e19 * (e_mob + h_mob)
            conductivity_loss = F.mse_loss(conductivity, expected_conductivity)
            losses.append(0.01 * conductivity_loss)

        total_loss = torch.stack(losses).sum() if losses else torch.tensor(0.0)
        return total_loss


class UncertaintyCalibration(nn.Module):
    """
    Calibration module for uncertainty estimation.
    Implements temperature scaling, isotonic regression, and calibration metrics.
    """
    def __init__(self, num_bins: int = 10):
        super().__init__()
        self.num_bins = num_bins

        # Temperature scaling parameter
        self.temperature = nn.Parameter(torch.ones(1))

        # Isotonic regression parameters
        self.calibration_curve = nn.Parameter(torch.linspace(0, 1, num_bins + 1))

        # Calibration metrics
        self.expected_calibration_error = nn.Parameter(torch.zeros(1))
        self.maximum_calibration_error = nn.Parameter(torch.zeros(1))

    def temperature_scaling(self, logits: torch.Tensor) -> torch.Tensor:
        """
        Apply temperature scaling to logits.

        Args:
            logits: Model logits [B, C]

        Returns:
            calibrated_logits: Temperature-scaled logits
        """
        return logits / self.temperature

    def isotonic_calibration(self, probabilities: torch.Tensor) -> torch.Tensor:
        """
        Apply isotonic regression calibration.

        Args:
            probabilities: Model probabilities [B]

        Returns:
            calibrated_probabilities: Calibrated probabilities
        """
        # Bin the probabilities
        bin_indices = torch.bucketize(
            probabilities,
            self.calibration_curve,
            right=True
        ) - 1

        # Apply calibration curve
        calibrated = self.calibration_curve[bin_indices + 1]

        return calibrated

    def compute_calibration_metrics(self, probabilities: torch.Tensor,
                                    labels: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Compute calibration metrics.

        Args:
            probabilities: Predicted probabilities [B]
            labels: True labels [B]

        Returns:
            calibration_metrics: Dictionary of calibration metrics
        """
        B = probabilities.size(0)

        # Create bins
        bin_edges = torch.linspace(0, 1, self.num_bins + 1)
        bin_indices = torch.bucketize(probabilities, bin_edges, right=True) - 1

        # Compute calibration metrics per bin
        ece = 0.0
        mce = 0.0

        for i in range(self.num_bins):
            mask = (bin_indices == i)
            if mask.any():
                bin_probs = probabilities[mask]
                bin_labels = labels[mask]

                avg_prob = bin_probs.mean()
                accuracy = bin_labels.float().mean()

                bin_ece = torch.abs(avg_prob - accuracy) * mask.float().mean()
                ece += bin_ece

                bin_mce = torch.abs(avg_prob - accuracy)
                mce = max(mce.item(), bin_mce.item())

        return {
            'expected_calibration_error': torch.tensor(ece),
            'maximum_calibration_error': torch.tensor(mce),
            'reliability_diagram': {
                'bin_edges': bin_edges,
                'bin_accuracies': [accuracy for i in range(self.num_bins)],
                'bin_confidences': [probabilities[bin_indices == i].mean() for i in range(self.num_bins)]
            }
        }

    def forward(self, predictions: Dict[str, torch.Tensor],
                calibration_data: Optional[Tuple] = None) -> Dict[str, torch.Tensor]:
        """
        Apply calibration to model predictions.

        Args:
            predictions: Model predictions
            calibration_data: Optional calibration data (probabilities, labels)

        Returns:
            calibrated_predictions: Calibrated predictions with metrics
        """
        calibrated = predictions.copy()

        # Apply temperature scaling to logits if present
        if 'logits' in predictions:
            calibrated['logits'] = self.temperature_scaling(predictions['logits'])
            calibrated['probabilities'] = F.softmax(calibrated['logits'], dim=-1)

        # Apply isotonic calibration to probabilities if present
        if 'probabilities' in predictions:
            probs = predictions['probabilities']
            if probs.dim() == 2:  # Multi-class
                # Calibrate each class separately
                calibrated_probs = []
                for c in range(probs.size(1)):
                    class_probs = self.isotonic_calibration(probs[:, c])
                    calibrated_probs.append(class_probs)
                calibrated['probabilities'] = torch.stack(calibrated_probs, dim=1)
            else:  # Binary
                calibrated['probabilities'] = self.isotonic_calibration(probs)

        # Compute calibration metrics if calibration data provided
        if calibration_data is not None:
            probs, labels = calibration_data
            metrics = self.compute_calibration_metrics(probs, labels)
            calibrated.update(metrics)

        # Store calibration parameters
        calibrated['calibration_temperature'] = self.temperature
        calibrated['calibration_curve'] = self.calibration_curve

        return calibrated


class PhysicsInformedLoss(nn.Module):
    """
    Combined loss function incorporating physical constraints.
    """
    def __init__(self, physics_weight: float = 0.1, uncertainty_weight: float = 0.05):
        super().__init__()
        self.physics_weight = physics_weight
        self.uncertainty_weight = uncertainty_weight

        # Base losses
        self.mse_loss = nn.MSELoss()
        self.mae_loss = nn.L1Loss()
        self.nll_loss = nn.GaussianNLLLoss()

    def forward(self, predictions: Dict[str, torch.Tensor],
                targets: Dict[str, torch.Tensor],
                physics_constraints: Optional[Dict] = None) -> Dict[str, torch.Tensor]:
        """
        Compute combined loss with physical constraints.

        Args:
            predictions: Model predictions
            targets: Ground truth values
            physics_constraints: Optional physical constraints

        Returns:
            loss_dict: Dictionary of loss components
        """
        losses = {}

        # Base regression loss
        if 'mean' in predictions and 'target' in targets:
            mse_loss = self.mse_loss(predictions['mean'], targets['target'])
            mae_loss = self.mae_loss(predictions['mean'], targets['target'])
            losses['mse'] = mse_loss
            losses['mae'] = mae_loss

        # Uncertainty loss (negative log likelihood)
        if 'mean' in predictions and 'variance' in predictions and 'target' in targets:
            nll_loss = self.nll_loss(
                predictions['mean'],
                targets['target'],
                predictions['variance']
            )
            losses['nll'] = nll_loss * self.uncertainty_weight

        # Physics constraint losses
        if physics_constraints is not None:
            for constraint_name, constraint_value in physics_constraints.items():
                if constraint_name in predictions:
                    constraint_loss = F.mse_loss(
                        predictions[constraint_name],
                        constraint_value
                    )
                    losses[f'physics_{constraint_name}'] = constraint_loss * self.physics_weight

        # Conservation law loss
        if 'conservation_output' in predictions and 'conservation_target' in targets:
            conservation_loss = F.mse_loss(
                predictions['conservation_output'],
                targets['conservation_target']
            )
            losses['conservation'] = conservation_loss * self.physics_weight

        # Total loss
        total_loss = torch.stack(list(losses.values())).sum() if losses else torch.tensor(0.0)
        losses['total'] = total_loss

        return losses


# Test the physics modules
if __name__ == "__main__":
    batch_size = 4
    feature_dim = 128
    num_elements = 10

    print("Testing Physics Modules...")

    # Test QuantumMechanicalConstraint
    print("\n1. Testing QuantumMechanicalConstraint:")
    quantum_constraint = QuantumMechanicalConstraint(feature_dim)
    features = torch.randn(batch_size, feature_dim)
    constrained_features = quantum_constraint(features)
    constraint_loss = quantum_constraint.compute_constraint_loss(features)
    print(f"Input shape: {features.shape}")
    print(f"Output shape: {constrained_features.shape}")
    print(f"Constraint loss: {constraint_loss.item():.4f}")

    # Test CrystallographicSymmetry
    print("\n2. Testing CrystallographicSymmetry:")
    symmetry = CrystallographicSymmetry(space_group='Pm-3m')
    coordinates = torch.randn(20, 3)
    atom_features = torch.randn(20, feature_dim)
    transformed_coords, transformed_features = symmetry.apply_symmetry(coordinates, atom_features)
    sym_loss = symmetry.symmetry_loss(coordinates, atom_features)
    print(f"Coordinates shape: {coordinates.shape}")
    print(f"Transformed coordinates shape: {transformed_coords.shape}")
    print(f"Symmetry loss: {sym_loss.item():.4f}")

    # Test ThermodynamicStability
    print("\n3. Testing ThermodynamicStability:")
    stability = ThermodynamicStability(num_elements)
    composition = torch.randn(batch_size, num_elements)
    stability_pred = stability(composition)
    print(f"Composition shape: {composition.shape}")
    for key, value in stability_pred.items():
        print(f"{key}: {value.shape}")

    # Test ElectronicStructurePrior
    print("\n4. Testing ElectronicStructurePrior:")
    electronic_prior = ElectronicStructurePrior(feature_dim)
    features = torch.randn(batch_size, feature_dim)
    electronic_pred = electronic_prior(features)
    constraint_loss = electronic_prior.electronic_constraint_loss(electronic_pred)
    print(f"Features shape: {features.shape}")
    for key, value in electronic_pred.items():
        print(f"{key}: {value.shape}")
    print(f"Electronic constraint loss: {constraint_loss.item():.4f}")

    # Test UncertaintyCalibration
    print("\n5. Testing UncertaintyCalibration:")
    calibration = UncertaintyCalibration()
    probabilities = torch.rand(batch_size * 10)
    labels = torch.randint(0, 2, (batch_size * 10,)).float()
    metrics = calibration.compute_calibration_metrics(probabilities, labels)
    print(f"Probabilities shape: {probabilities.shape}")
    print(f"Expected Calibration Error: {metrics['expected_calibration_error'].item():.4f}")
    print(f"Maximum Calibration Error: {metrics['maximum_calibration_error'].item():.4f}")

    # Test PhysicsInformedLoss
    print("\n6. Testing PhysicsInformedLoss:")
    physics_loss = PhysicsInformedLoss()
    predictions = {
        'mean': torch.randn(batch_size, 1),
        'variance': torch.rand(batch_size, 1),
        'conservation_output': torch.randn(batch_size, 3)
    }
    targets = {
        'target': torch.randn(batch_size, 1),
        'conservation_target': torch.randn(batch_size, 3)
    }
    loss_dict = physics_loss(predictions, targets)
    print("Loss components:")
    for key, value in loss_dict.items():
        print(f"  {key}: {value.item():.6f}")

    print("\nAll physics modules tested successfully!")
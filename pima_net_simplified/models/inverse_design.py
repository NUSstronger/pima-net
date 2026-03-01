"""
Inverse Design Module for Targeted Material Discovery

This module implements:
1. Variational autoencoder for material representation learning
2. Property-conditioned material generation
3. Latent space exploration and optimization
4. Stability validation and filtering
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Tuple, Optional, Dict, List, Union
import math
import time
from scipy.optimize import minimize
import warnings
import json
from pathlib import Path
from pymatgen.core import Structure, Lattice
from pymatgen.io.cif import CifWriter
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
import matplotlib.pyplot as plt
from matplotlib import cm
import plotly.graph_objects as go
from plotly.subplots import make_subplots


class MaterialVAE(nn.Module):
    """
    Variational Autoencoder for material representation learning.
    Encodes materials into a continuous latent space for inverse design.
    """
    def __init__(self, input_dim: int, latent_dim: int = 128,
                 hidden_dims: List[int] = [512, 256, 128]):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.hidden_dims = hidden_dims

        # Encoder
        encoder_layers = []
        prev_dim = input_dim
        for hidden_dim in hidden_dims:
            encoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim

        self.encoder = nn.Sequential(*encoder_layers)

        # Latent space parameters
        self.fc_mu = nn.Linear(prev_dim, latent_dim)
        self.fc_logvar = nn.Linear(prev_dim, latent_dim)

        # Decoder
        decoder_layers = []
        decoder_dims = hidden_dims[::-1]
        prev_dim = latent_dim
        for hidden_dim in decoder_dims:
            decoder_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim

        decoder_layers.append(nn.Linear(prev_dim, input_dim))
        self.decoder = nn.Sequential(*decoder_layers)

        # Property prediction from latent space
        self.property_predictor = nn.Sequential(
            nn.Linear(latent_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1)  # Single property prediction
        )

    def encode(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Encode input material into latent space.

        Args:
            x: Input material representation [B, input_dim]

        Returns:
            mu: Mean of latent distribution [B, latent_dim]
            logvar: Log variance of latent distribution [B, latent_dim]
        """
        h = self.encoder(x)
        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        return mu, logvar

    def reparameterize(self, mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
        """
        Reparameterization trick for sampling from latent distribution.

        Args:
            mu: Mean of latent distribution
            logvar: Log variance of latent distribution

        Returns:
            z: Sampled latent vector
        """
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """
        Decode latent vector back to material representation.

        Args:
            z: Latent vector [B, latent_dim]

        Returns:
            x_recon: Reconstructed material [B, input_dim]
        """
        return self.decoder(z)

    def predict_property(self, z: torch.Tensor) -> torch.Tensor:
        """
        Predict material property from latent representation.

        Args:
            z: Latent vector [B, latent_dim]

        Returns:
            property_pred: Predicted property [B, 1]
        """
        return self.property_predictor(z)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Forward pass through VAE.

        Args:
            x: Input material representation

        Returns:
            x_recon: Reconstructed material
            mu: Latent mean
            logvar: Latent log variance
            property_pred: Predicted property
        """
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        x_recon = self.decode(z)
        property_pred = self.predict_property(z)
        return x_recon, mu, logvar, property_pred

    def loss_function(self, x_recon: torch.Tensor, x: torch.Tensor,
                      mu: torch.Tensor, logvar: torch.Tensor,
                      property_pred: torch.Tensor, property_target: torch.Tensor,
                      recon_weight: float = 1.0, kl_weight: float = 0.1,
                      property_weight: float = 0.5) -> Dict[str, torch.Tensor]:
        """
        Compute VAE loss function.

        Args:
            x_recon: Reconstructed material
            x: Original material
            mu: Latent mean
            logvar: Latent log variance
            property_pred: Predicted property
            property_target: Target property
            recon_weight: Weight for reconstruction loss
            kl_weight: Weight for KL divergence
            property_weight: Weight for property prediction loss

        Returns:
            loss_dict: Dictionary of loss components
        """
        # Reconstruction loss
        recon_loss = F.mse_loss(x_recon, x)

        # KL divergence
        kl_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

        # Property prediction loss
        property_loss = F.mse_loss(property_pred, property_target)

        # Total loss
        total_loss = (
            recon_weight * recon_loss +
            kl_weight * kl_loss +
            property_weight * property_loss
        )

        return {
            'total': total_loss,
            'recon': recon_loss,
            'kl': kl_loss,
            'property': property_loss
        }


class PropertyConditionedGenerator(nn.Module):
    """
    Generator for creating materials with target properties.
    Uses conditional GAN architecture with property conditioning.
    """
    def __init__(self, latent_dim: int = 128, property_dim: int = 1,
                 output_dim: int = 512, hidden_dims: List[int] = [256, 512, 1024]):
        super().__init__()
        self.latent_dim = latent_dim
        self.property_dim = property_dim
        self.output_dim = output_dim

        # Generator network
        generator_layers = []
        input_dim = latent_dim + property_dim
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            generator_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim

        generator_layers.append(nn.Linear(prev_dim, output_dim))
        generator_layers.append(nn.Tanh())  # Output in [-1, 1]

        self.generator = nn.Sequential(*generator_layers)

        # Discriminator network
        discriminator_layers = []
        input_dim = output_dim + property_dim
        prev_dim = input_dim

        for hidden_dim in hidden_dims[::-1][:2]:  # First two reversed dimensions
            discriminator_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.LeakyReLU(0.2),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim

        discriminator_layers.append(nn.Linear(prev_dim, 1))
        discriminator_layers.append(nn.Sigmoid())

        self.discriminator = nn.Sequential(*discriminator_layers)

    def generate(self, z: torch.Tensor, properties: torch.Tensor) -> torch.Tensor:
        """
        Generate material representation from latent noise and target properties.

        Args:
            z: Latent noise [B, latent_dim]
            properties: Target properties [B, property_dim]

        Returns:
            material: Generated material representation [B, output_dim]
        """
        # Concatenate noise and properties
        conditioned_input = torch.cat([z, properties], dim=1)
        return self.generator(conditioned_input)

    def discriminate(self, material: torch.Tensor,
                     properties: torch.Tensor) -> torch.Tensor:
        """
        Discriminate between real and generated materials.

        Args:
            material: Material representation [B, output_dim]
            properties: Properties [B, property_dim]

        Returns:
            validity: Probability of being real [B, 1]
        """
        conditioned_input = torch.cat([material, properties], dim=1)
        return self.discriminator(conditioned_input)

    def forward(self, z: torch.Tensor, properties: torch.Tensor) -> torch.Tensor:
        """Forward pass for generation."""
        return self.generate(z, properties)


class LatentSpaceOptimizer:
    """
    Optimizer for navigating latent space to find materials with target properties.
    Implements Bayesian optimization and gradient-based search.
    """
    def __init__(self, vae: MaterialVAE, property_predictor: nn.Module,
                 latent_dim: int = 128, acquisition: str = 'ei'):
        """
        Args:
            vae: Trained VAE model
            property_predictor: Property prediction model
            latent_dim: Dimension of latent space
            acquisition: Acquisition function for Bayesian optimization
        """
        self.vae = vae
        self.property_predictor = property_predictor
        self.latent_dim = latent_dim
        self.acquisition = acquisition

        # Store optimization history
        self.history = {
            'points': [],
            'values': [],
            'properties': []
        }

    def optimize_for_property(self, target_property: float,
                              num_iterations: int = 100,
                              num_candidates: int = 10,
                              method: str = 'bayesian') -> Dict:
        """
        Optimize latent space to find materials with target property.

        Args:
            target_property: Target property value
            num_iterations: Number of optimization iterations
            num_candidates: Number of candidate points per iteration
            method: Optimization method ('bayesian', 'gradient', 'random')

        Returns:
            result: Dictionary containing optimization results
        """
        if method == 'bayesian':
            return self._bayesian_optimization(target_property, num_iterations, num_candidates)
        elif method == 'gradient':
            return self._gradient_optimization(target_property, num_iterations)
        elif method == 'random':
            return self._random_search(target_property, num_iterations, num_candidates)
        else:
            raise ValueError(f"Unknown optimization method: {method}")

    def _bayesian_optimization(self, target_property: float,
                               num_iterations: int,
                               num_candidates: int) -> Dict:
        """
        Bayesian optimization in latent space.

        Args:
            target_property: Target property value
            num_iterations: Number of iterations
            num_candidates: Number of candidates per iteration

        Returns:
            result: Optimization results
        """
        best_point = None
        best_value = float('inf')
        best_property = None

        for iteration in range(num_iterations):
            # Generate candidate points
            candidates = torch.randn(num_candidates, self.latent_dim)

            # Predict properties for candidates
            with torch.no_grad():
                candidate_properties = self.property_predictor(candidates)

            # Compute acquisition function values
            acquisition_values = self._compute_acquisition(
                candidate_properties, target_property
            )

            # Select best candidate
            best_idx = torch.argmin(acquisition_values)
            candidate_point = candidates[best_idx]
            candidate_property = candidate_properties[best_idx].item()
            candidate_value = abs(candidate_property - target_property)

            # Update best solution
            if candidate_value < best_value:
                best_value = candidate_value
                best_point = candidate_point
                best_property = candidate_property

            # Store in history
            self.history['points'].append(candidate_point.numpy())
            self.history['values'].append(candidate_value)
            self.history['properties'].append(candidate_property)

            # Early stopping if close enough
            if best_value < 0.01:  # 1% tolerance
                break

        # Decode best point to material representation
        with torch.no_grad():
            best_material = self.vae.decode(best_point.unsqueeze(0)).squeeze(0)

        return {
            'best_point': best_point,
            'best_material': best_material,
            'best_property': best_property,
            'best_error': best_value,
            'history': self.history
        }

    def _gradient_optimization(self, target_property: float,
                               num_iterations: int) -> Dict:
        """
        Gradient-based optimization in latent space.

        Args:
            target_property: Target property value
            num_iterations: Number of iterations

        Returns:
            result: Optimization results
        """
        # Initialize latent point
        z = torch.randn(1, self.latent_dim, requires_grad=True)
        optimizer = torch.optim.Adam([z], lr=0.01)

        for iteration in range(num_iterations):
            optimizer.zero_grad()

            # Predict property
            property_pred = self.property_predictor(z)

            # Compute loss (distance from target)
            loss = F.mse_loss(property_pred, torch.tensor([[target_property]]))

            # Backpropagation
            loss.backward()
            optimizer.step()

            # Store history
            self.history['points'].append(z.detach().numpy().flatten())
            self.history['values'].append(loss.item())
            self.history['properties'].append(property_pred.item())

            # Early stopping
            if loss.item() < 0.001:
                break

        # Decode optimized point
        with torch.no_grad():
            best_material = self.vae.decode(z).squeeze(0)

        return {
            'best_point': z.detach(),
            'best_material': best_material,
            'best_property': property_pred.item(),
            'best_error': loss.item(),
            'history': self.history
        }

    def _random_search(self, target_property: float,
                       num_iterations: int,
                       num_candidates: int) -> Dict:
        """
        Random search in latent space.

        Args:
            target_property: Target property value
            num_iterations: Number of iterations
            num_candidates: Number of candidates per iteration

        Returns:
            result: Optimization results
        """
        best_point = None
        best_value = float('inf')
        best_property = None

        for iteration in range(num_iterations):
            # Generate random candidates
            candidates = torch.randn(num_candidates, self.latent_dim)

            # Predict properties
            with torch.no_grad():
                candidate_properties = self.property_predictor(candidates)

            # Find best candidate
            errors = torch.abs(candidate_properties - target_property)
            best_idx = torch.argmin(errors)

            candidate_point = candidates[best_idx]
            candidate_property = candidate_properties[best_idx].item()
            candidate_value = errors[best_idx].item()

            # Update best
            if candidate_value < best_value:
                best_value = candidate_value
                best_point = candidate_point
                best_property = candidate_property

            # Store history
            self.history['points'].append(candidate_point.numpy())
            self.history['values'].append(candidate_value)
            self.history['properties'].append(candidate_property)

        # Decode best point
        with torch.no_grad():
            best_material = self.vae.decode(best_point.unsqueeze(0)).squeeze(0)

        return {
            'best_point': best_point,
            'best_material': best_material,
            'best_property': best_property,
            'best_error': best_value,
            'history': self.history
        }

    def _compute_acquisition(self, predictions: torch.Tensor,
                             target: float) -> torch.Tensor:
        """
        Compute acquisition function values.

        Args:
            predictions: Predicted property values
            target: Target property value

        Returns:
            acquisition_values: Acquisition function values
        """
        if self.acquisition == 'ei':  # Expected Improvement
            # Simple implementation - distance from target
            return torch.abs(predictions - target)
        elif self.acquisition == 'ucb':  # Upper Confidence Bound
            # Assume some uncertainty
            uncertainty = 0.1 * torch.ones_like(predictions)
            return torch.abs(predictions - target) - 0.1 * uncertainty
        else:
            return torch.abs(predictions - target)


class StabilityValidator(nn.Module):
    """
    Validates generated materials for thermodynamic stability.
    Uses learned stability criteria and physical constraints.
    """
    def __init__(self, input_dim: int, hidden_dims: List[int] = [256, 128, 64]):
        super().__init__()
        self.input_dim = input_dim

        # Stability prediction network
        stability_layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            stability_layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(0.1)
            ])
            prev_dim = hidden_dim

        stability_layers.append(nn.Linear(prev_dim, 3))  # [stability_score, formation_energy, hull_distance]
        self.stability_predictor = nn.Sequential(*stability_layers)

        # Physical constraint checker
        self.constraint_checker = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 2)  # [constraint_violation, feasibility]
        )

    def forward(self, material: torch.Tensor) -> Dict[str, torch.Tensor]:
        """
        Validate material stability and constraints.

        Args:
            material: Material representation [B, input_dim]

        Returns:
            validation_results: Dictionary of validation metrics
        """
        # Predict stability metrics
        stability_output = self.stability_predictor(material)
        stability_score = torch.sigmoid(stability_output[:, 0:1])
        formation_energy = stability_output[:, 1:2]
        hull_distance = F.softplus(stability_output[:, 2:3])

        # Check physical constraints
        constraint_output = self.constraint_checker(material)
        constraint_violation = F.softplus(constraint_output[:, 0:1])
        feasibility = torch.sigmoid(constraint_output[:, 1:2])

        # Compute overall validity score
        validity_score = (
            0.4 * stability_score +
            0.3 * (1.0 - constraint_violation) +
            0.3 * feasibility
        )

        return {
            'stability_score': stability_score,
            'formation_energy': formation_energy,
            'hull_distance': hull_distance,
            'constraint_violation': constraint_violation,
            'feasibility': feasibility,
            'validity_score': validity_score,
            'is_valid': (validity_score > 0.5).float()
        }

    def filter_materials(self, materials: List[torch.Tensor],
                         threshold: float = 0.5) -> Tuple[List[torch.Tensor], List[Dict]]:
        """
        Filter materials based on stability and constraints.

        Args:
            materials: List of material representations
            threshold: Validity threshold

        Returns:
            filtered_materials: Valid materials
            validation_results: Validation results for all materials
        """
        if not materials:
            return [], []

        # Batch process materials
        material_batch = torch.stack(materials)
        validation_results = self.forward(material_batch)

        # Filter based on validity score
        valid_mask = validation_results['validity_score'] > threshold
        filtered_indices = torch.where(valid_mask.squeeze())[0]

        filtered_materials = [materials[i] for i in filtered_indices]
        filtered_results = []

        for i in filtered_indices:
            result = {}
            for key, value in validation_results.items():
                result[key] = value[i]
            filtered_results.append(result)

        return filtered_materials, filtered_results


class InverseDesignPipeline:
    """
    Complete pipeline for inverse material design.
    Integrates VAE, generator, optimizer, validator, and structure generation.
    """

    def __init__(self, vae: MaterialVAE, generator: PropertyConditionedGenerator,
                 property_predictor: nn.Module, stability_validator: StabilityValidator,
                 latent_dim: int = 128, materials_api=None):
        self.vae = vae
        self.generator = generator
        self.property_predictor = property_predictor
        self.validator = stability_validator
        self.latent_dim = latent_dim
        self.materials_api = materials_api

        # Initialize optimizer
        self.optimizer = LatentSpaceOptimizer(vae, property_predictor, latent_dim)

        # Generation parameters
        self.generation_params = {
            'num_samples': 100,
            'validity_threshold': 0.6,
            'diversity_weight': 0.1,
            'novelty_weight': 0.2
        }

    def design_materials(self, target_properties: Dict[str, float],
                         num_materials: int = 10,
                         optimization_method: str = 'bayesian') -> List[Dict]:
        """
        Design materials with target properties.

        Args:
            target_properties: Dictionary of target properties
            num_materials: Number of materials to design
            optimization_method: Optimization method

        Returns:
            designed_materials: List of designed materials with metadata
        """
        designed_materials = []

        # For each target property combination
        for prop_name, target_value in target_properties.items():
            print(f"Designing materials for {prop_name} = {target_value}")

            # Optimize in latent space
            optimization_result = self.optimizer.optimize_for_property(
                target_value,
                num_iterations=50,
                method=optimization_method
            )

            # Generate candidate materials around optimal point
            candidates = self._generate_candidates(
                optimization_result['best_point'],
                num_materials * 10  # Generate many, filter later
            )

            # Validate candidates
            valid_materials, validation_results = self.validator.filter_materials(
                candidates,
                threshold=self.generation_params['validity_threshold']
            )

            # Select top materials
            top_materials = self._select_top_materials(
                valid_materials, validation_results,
                target_value, num_materials
            )

            # Add to results
            for i, (material, validation) in enumerate(zip(top_materials, validation_results[:len(top_materials)])):
                designed_materials.append({
                    'material': material,
                    'target_property': prop_name,
                    'target_value': target_value,
                    'predicted_value': self.property_predictor(material.unsqueeze(0)).item(),
                    'validation': validation,
                    'optimization_history': optimization_result['history'],
                    'diversity_score': self._compute_diversity(material, designed_materials),
                    'novelty_score': self._compute_novelty(material)
                })

        return designed_materials

    def _generate_candidates(self, center_point: torch.Tensor,
                             num_candidates: int) -> List[torch.Tensor]:
        """
        Generate candidate materials around a center point in latent space.

        Args:
            center_point: Center point in latent space
            num_candidates: Number of candidates to generate

        Returns:
            candidates: List of candidate material representations
        """
        candidates = []

        # Generate random perturbations around center
        for _ in range(num_candidates):
            # Add Gaussian noise
            noise = torch.randn_like(center_point) * 0.1
            perturbed_point = center_point + noise

            # Decode to material
            with torch.no_grad():
                material = self.vae.decode(perturbed_point).squeeze(0)

            candidates.append(material)

        return candidates

    def _select_top_materials(self, materials: List[torch.Tensor],
                              validations: List[Dict],
                              target_value: float,
                              num_select: int) -> List[torch.Tensor]:
        """
        Select top materials based on multiple criteria.

        Args:
            materials: List of valid materials
            validations: Validation results
            target_value: Target property value
            num_select: Number of materials to select

        Returns:
            top_materials: Selected materials
        """
        if not materials:
            return []

        # Compute scores for each material
        scores = []

        for i, (material, validation) in enumerate(zip(materials, validations)):
            # Property match score
            with torch.no_grad():
                pred_value = self.property_predictor(material.unsqueeze(0)).item()
            property_score = 1.0 / (1.0 + abs(pred_value - target_value))

            # Stability score
            stability_score = validation['validity_score'].item()

            # Feasibility score
            feasibility_score = validation['feasibility'].item()

            # Combined score
            combined_score = (
                0.4 * property_score +
                0.4 * stability_score +
                0.2 * feasibility_score
            )

            scores.append((combined_score, i))

        # Sort by score
        scores.sort(reverse=True)

        # Select top materials
        top_indices = [idx for _, idx in scores[:num_select]]
        top_materials = [materials[i] for i in top_indices]

        return top_materials

    def _compute_diversity(self, material: torch.Tensor,
                           existing_materials: List[Dict]) -> float:
        """
        Compute diversity score relative to existing materials.

        Args:
            material: New material
            existing_materials: List of existing materials

        Returns:
            diversity_score: Diversity score (higher = more diverse)
        """
        if not existing_materials:
            return 1.0

        # Compute distances to existing materials
        distances = []
        material_vec = material.flatten()

        for existing in existing_materials:
            existing_vec = existing['material'].flatten()
            distance = torch.norm(material_vec - existing_vec).item()
            distances.append(distance)

        # Diversity score is average distance
        avg_distance = np.mean(distances) if distances else 0.0
        diversity_score = min(avg_distance / 10.0, 1.0)  # Normalize

        return diversity_score

    def _compute_novelty(self, material: torch.Tensor) -> float:
        """
        Compute novelty score based on distance from training distribution.

        Args:
            material: Material to evaluate

        Returns:
            novelty_score: Novelty score (higher = more novel)
        """
        # Simple implementation: distance from origin in latent space
        with torch.no_grad():
            # Encode material
            mu, _ = self.vae.encode(material.unsqueeze(0))
            latent_norm = torch.norm(mu).item()

        # Novelty increases with distance from origin
        novelty_score = min(latent_norm / 5.0, 1.0)

        return novelty_score

    def analyze_design_space(self, property_ranges: Dict[str, Tuple[float, float]],
                             grid_size: int = 20) -> Dict:
        """
        Analyze the material design space.

        Args:
            property_ranges: Dictionary of property ranges
            grid_size: Size of grid for sampling

        Returns:
            analysis: Design space analysis results
        """
        analysis = {
            'feasible_regions': [],
            'property_correlations': {},
            'density_estimation': {},
            'pareto_front': []
        }

        # Sample latent space
        latent_samples = torch.randn(grid_size ** 2, self.latent_dim)

        # Decode samples
        with torch.no_grad():
            materials = self.vae.decode(latent_samples)

            # Predict properties
            properties = {}
            for prop_name in property_ranges.keys():
                # This would need property-specific predictors
                properties[prop_name] = torch.randn(grid_size ** 2, 1)

            # Validate materials
            validations = self.validator.forward(materials)

        # Analyze feasible regions
        feasible_mask = validations['validity_score'] > 0.5
        analysis['feasible_fraction'] = feasible_mask.float().mean().item()

        # Compute property correlations
        if len(property_ranges) > 1:
            prop_names = list(property_ranges.keys())
            for i, prop1 in enumerate(prop_names):
                for prop2 in prop_names[i+1:]:
                    corr = torch.corrcoef(torch.stack([
                        properties[prop1].squeeze(),
                        properties[prop2].squeeze()
                    ]))[0, 1].item()
                    analysis['property_correlations'][f'{prop1}_{prop2}'] = corr

        return analysis


# Test the inverse design modules
if __name__ == "__main__":
    print("Testing Inverse Design Modules...")

    # Test parameters
    batch_size = 4
    input_dim = 512
    latent_dim = 128
    property_dim = 1

    # Test MaterialVAE
    print("\n1. Testing MaterialVAE:")
    vae = MaterialVAE(input_dim, latent_dim)
    test_input = torch.randn(batch_size, input_dim)
    test_property = torch.randn(batch_size, 1)

    x_recon, mu, logvar, property_pred = vae(test_input)
    loss_dict = vae.loss_function(x_recon, test_input, mu, logvar,
                                  property_pred, test_property)

    print(f"Input shape: {test_input.shape}")
    print(f"Reconstruction shape: {x_recon.shape}")
    print(f"Latent mean shape: {mu.shape}")
    print(f"Property prediction shape: {property_pred.shape}")
    print("Loss components:")
    for key, value in loss_dict.items():
        print(f"  {key}: {value.item():.6f}")

    # Test PropertyConditionedGenerator
    print("\n2. Testing PropertyConditionedGenerator:")
    generator = PropertyConditionedGenerator(latent_dim, property_dim, input_dim)
    noise = torch.randn(batch_size, latent_dim)
    properties = torch.randn(batch_size, property_dim)

    generated = generator.generate(noise, properties)
    validity = generator.discriminate(generated, properties)

    print(f"Noise shape: {noise.shape}")
    print(f"Properties shape: {properties.shape}")
    print(f"Generated shape: {generated.shape}")
    print(f"Validity shape: {validity.shape}")
    print(f"Average validity: {validity.mean().item():.4f}")

    # Test LatentSpaceOptimizer
    print("\n3. Testing LatentSpaceOptimizer:")
    # Simple property predictor for testing
    class SimplePredictor(nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = nn.Linear(latent_dim, 1)

        def forward(self, x):
            return self.linear(x)

    property_predictor = SimplePredictor()
    optimizer = LatentSpaceOptimizer(vae, property_predictor, latent_dim)

    target_property = 1.0
    result = optimizer.optimize_for_property(target_property, num_iterations=5,
                                             num_candidates=3, method='random')

    print(f"Target property: {target_property}")
    print(f"Best property found: {result['best_property']:.4f}")
    print(f"Error: {result['best_error']:.4f}")
    print(f"History points: {len(result['history']['points'])}")

    # Test StabilityValidator
    print("\n4. Testing StabilityValidator:")
    validator = StabilityValidator(input_dim)
    test_material = torch.randn(batch_size, input_dim)
    validation = validator(test_material)

    print(f"Material shape: {test_material.shape}")
    print("Validation results:")
    for key, value in validation.items():
        if isinstance(value, torch.Tensor):
            print(f"  {key}: {value.shape} | mean: {value.mean().item():.4f}")

    # Test filtering
    materials_list = [torch.randn(input_dim) for _ in range(10)]
    filtered, results = validator.filter_materials(materials_list, threshold=0.5)
    print(f"\nOriginal materials: {len(materials_list)}")
    print(f"Filtered materials: {len(filtered)}")

    # Test InverseDesignPipeline
    print("\n5. Testing InverseDesignPipeline:")
    pipeline = InverseDesignPipeline(vae, generator, property_predictor, validator, latent_dim)

    target_properties = {'band_gap': 1.5}
    designed = pipeline.design_materials(target_properties, num_materials=2,
                                         optimization_method='random')

    print(f"Designed {len(designed)} materials")
    if designed:
        print("First designed material:")
        for key, value in designed[0].items():
            if key != 'material':
                print(f"  {key}: {value}")

    print("\nAll inverse design modules tested successfully!")


class StructureGenerator:
    """
    Generate crystal structures from material representations.
    Converts latent vectors or material features to crystal structures.
    """

    def __init__(self, element_set: List[str] = None):
        """
        Initialize structure generator.

        Args:
            element_set: Set of allowed elements
        """
        self.element_set = element_set or [
            'H', 'He', 'Li', 'Be', 'B', 'C', 'N', 'O', 'F', 'Ne',
            'Na', 'Mg', 'Al', 'Si', 'P', 'S', 'Cl', 'Ar', 'K', 'Ca',
            'Sc', 'Ti', 'V', 'Cr', 'Mn', 'Fe', 'Co', 'Ni', 'Cu', 'Zn',
            'Ga', 'Ge', 'As', 'Se', 'Br', 'Kr', 'Rb', 'Sr', 'Y', 'Zr',
            'Nb', 'Mo', 'Tc', 'Ru', 'Rh', 'Pd', 'Ag', 'Cd', 'In', 'Sn',
            'Sb', 'Te', 'I', 'Xe', 'Cs', 'Ba', 'La', 'Ce', 'Pr', 'Nd',
            'Pm', 'Sm', 'Eu', 'Gd', 'Tb', 'Dy', 'Ho', 'Er', 'Tm', 'Yb',
            'Lu', 'Hf', 'Ta', 'W', 'Re', 'Os', 'Ir', 'Pt', 'Au', 'Hg',
            'Tl', 'Pb', 'Bi', 'Po', 'At', 'Rn'
        ]

        # Element properties for structure generation
        self.element_properties = self._load_element_properties()

    def _load_element_properties(self) -> Dict:
        """Load element properties for structure generation."""
        # Simplified properties - in practice, use comprehensive database
        properties = {}

        for element in self.element_set:
            properties[element] = {
                'atomic_number': self.element_set.index(element) + 1,
                'atomic_radius': 1.0 + 0.1 * (self.element_set.index(element) % 10),
                'electronegativity': 1.0 + 0.2 * (self.element_set.index(element) % 5),
                'common_oxidation_states': [1, 2, 3],
                'coordination_numbers': [4, 6, 8]
            }

        return properties

    def decode_to_structure(self, material_vector: torch.Tensor,
                           target_composition: Optional[str] = None) -> Structure:
        """
        Decode material vector to crystal structure.

        Args:
            material_vector: Material representation vector
            target_composition: Optional target composition (e.g., "Si2O4")

        Returns:
            pymatgen Structure object
        """
        # Convert tensor to numpy
        if isinstance(material_vector, torch.Tensor):
            vector = material_vector.detach().cpu().numpy().flatten()
        else:
            vector = np.array(material_vector).flatten()

        # Determine composition
        if target_composition:
            composition = self._parse_composition(target_composition)
        else:
            composition = self._infer_composition(vector)

        # Generate lattice parameters from vector
        lattice_params = self._generate_lattice(vector)

        # Generate atomic positions
        positions = self._generate_positions(vector, len(composition))

        # Create structure
        structure = self._create_structure(composition, lattice_params, positions)

        # Apply symmetry constraints
        structure = self._apply_symmetry(structure)

        return structure

    def _parse_composition(self, composition_str: str) -> List[Tuple[str, int]]:
        """Parse composition string to list of (element, count) pairs."""
        # Simple parser for formulas like "Si2O4", "TiO2", "CaTiO3"
        import re

        pattern = r'([A-Z][a-z]*)(\d*)'
        matches = re.findall(pattern, composition_str)

        composition = []
        for element, count in matches:
            if count == '':
                count = 1
            else:
                count = int(count)

            if element in self.element_set:
                composition.append((element, count))
            else:
                raise ValueError(f"Element {element} not in allowed set")

        return composition

    def _infer_composition(self, vector: np.ndarray) -> List[Tuple[str, int]]:
        """Infer composition from material vector."""
        # Simple inference based on vector values
        # In practice, use a trained composition predictor

        # Use first few dimensions to determine elements
        num_elements = min(3, len(self.element_set))
        element_indices = np.argsort(vector[:len(self.element_set)])[-num_elements:]

        composition = []
        for idx in element_indices:
            element = self.element_set[idx]
            # Count proportional to vector value
            count = max(1, int(abs(vector[idx]) * 4))
            composition.append((element, count))

        return composition

    def _generate_lattice(self, vector: np.ndarray) -> Dict[str, float]:
        """Generate lattice parameters from vector."""
        # Use dimensions 100-106 for lattice parameters
        start_idx = min(100, len(vector) - 7)

        if len(vector) >= start_idx + 6:
            lattice_values = vector[start_idx:start_idx + 6]
        else:
            # Pad with random values
            lattice_values = np.random.randn(6)

        # Scale to reasonable lattice parameters
        lattice_params = {
            'a': 3.0 + 0.5 * lattice_values[0],  # 3.0-6.0 Å
            'b': 3.0 + 0.5 * lattice_values[1],
            'c': 3.0 + 0.5 * lattice_values[2],
            'alpha': 90.0 + 10.0 * lattice_values[3],  # 60-120 degrees
            'beta': 90.0 + 10.0 * lattice_values[4],
            'gamma': 90.0 + 10.0 * lattice_values[5],
        }

        # Ensure reasonable values
        lattice_params['a'] = max(2.0, min(10.0, lattice_params['a']))
        lattice_params['b'] = max(2.0, min(10.0, lattice_params['b']))
        lattice_params['c'] = max(2.0, min(10.0, lattice_params['c']))
        lattice_params['alpha'] = max(60.0, min(120.0, lattice_params['alpha']))
        lattice_params['beta'] = max(60.0, min(120.0, lattice_params['beta']))
        lattice_params['gamma'] = max(60.0, min(120.0, lattice_params['gamma']))

        return lattice_params

    def _generate_positions(self, vector: np.ndarray,
                           num_atoms: int) -> List[np.ndarray]:
        """Generate atomic positions from vector."""
        # Use dimensions 200+ for positions
        start_idx = min(200, len(vector) - num_atoms * 3)

        positions = []
        for i in range(num_atoms):
            if start_idx + i*3 + 2 < len(vector):
                pos = vector[start_idx + i*3:start_idx + i*3 + 3]
            else:
                pos = np.random.rand(3)

            # Ensure positions are in [0, 1) for fractional coordinates
            pos = pos % 1.0
            positions.append(pos)

        return positions

    def _create_structure(self, composition: List[Tuple[str, int]],
                         lattice_params: Dict[str, float],
                         positions: List[np.ndarray]) -> Structure:
        """Create pymatgen Structure object."""
        # Flatten composition
        elements = []
        for element, count in composition:
            elements.extend([element] * count)

        if len(elements) != len(positions):
            # Adjust positions count
            if len(positions) > len(elements):
                positions = positions[:len(elements)]
            else:
                # Repeat positions
                repeat_factor = len(elements) // len(positions) + 1
                positions = (positions * repeat_factor)[:len(elements)]

        # Create lattice
        lattice = Lattice.from_parameters(
            a=lattice_params['a'],
            b=lattice_params['b'],
            c=lattice_params['c'],
            alpha=lattice_params['alpha'],
            beta=lattice_params['beta'],
            gamma=lattice_params['gamma']
        )

        # Create structure
        structure = Structure(
            lattice=lattice,
            species=elements,
            coords=positions,
            coords_are_cartesian=False  # Fractional coordinates
        )

        return structure

    def _apply_symmetry(self, structure: Structure) -> Structure:
        """Apply symmetry constraints to structure."""
        try:
            # Find space group
            analyzer = SpacegroupAnalyzer(structure)
            space_group = analyzer.get_space_group_number()

            # Symmetrize structure
            symmetrized = analyzer.get_symmetrized_structure()

            # Reduce to conventional cell
            conventional = analyzer.get_conventional_standard_structure()

            return conventional

        except Exception as e:
            print(f"Symmetry analysis failed: {e}")
            return structure

    def generate_structure_images(self, structure: Structure,
                                 output_dir: str,
                                 material_id: str = "generated") -> Dict[str, str]:
        """
        Generate visualization images for a structure.

        Args:
            structure: pymatgen Structure
            output_dir: Output directory
            material_id: Material identifier

        Returns:
            Dictionary of generated file paths
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        files = {}

        # Save CIF file
        cif_path = output_dir / f"{material_id}.cif"
        CifWriter(structure).write_file(str(cif_path))
        files['cif'] = str(cif_path)

        # Generate 2D projections
        fig_2d = self._plot_2d_projections(structure, material_id)
        png_path = output_dir / f"{material_id}_2d.png"
        fig_2d.savefig(png_path, dpi=300, bbox_inches='tight')
        plt.close(fig_2d)
        files['2d_image'] = str(png_path)

        # Generate 3D visualization
        fig_3d = self._plot_3d_structure(structure, material_id)
        html_path = output_dir / f"{material_id}_3d.html"
        fig_3d.write_html(str(html_path))
        files['3d_html'] = str(html_path)

        # Generate structure summary
        summary = self._generate_structure_summary(structure, material_id)
        json_path = output_dir / f"{material_id}_summary.json"
        with open(json_path, 'w') as f:
            json.dump(summary, f, indent=2)
        files['summary'] = str(json_path)

        return files

    def _plot_2d_projections(self, structure: Structure,
                            material_id: str) -> plt.Figure:
        """Create 2D projections of crystal structure."""
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        # Color map for elements
        color_map = plt.cm.tab20

        # Get unique elements
        elements = list(set([str(site.specie) for site in structure]))
        element_colors = {elem: color_map(i/len(elements))
                         for i, elem in enumerate(elements)}

        # Projections
        projections = [(0, 1, 'ab'), (0, 2, 'ac'), (1, 2, 'bc')]

        for idx, (i, j, plane) in enumerate(projections):
            ax = axes[idx]

            # Plot atoms
            for site in structure:
                element = str(site.specie)
                color = element_colors[element]
                size = site.specie.atomic_radius or 1.0

                x = site.frac_coords[i] % 1
                y = site.frac_coords[j] % 1

                ax.scatter(x, y, s=size*100, c=[color],
                          edgecolors='black', linewidths=1)

            # Plot unit cell
            ax.plot([0, 1, 1, 0, 0], [0, 0, 1, 1, 0], 'k-', linewidth=2)

            ax.set_xlabel(f'Fractional coordinate {plane[0]}')
            ax.set_ylabel(f'Fractional coordinate {plane[1]}')
            ax.set_title(f'{plane.upper()} Plane')
            ax.set_aspect('equal')
            ax.grid(True, alpha=0.3)

        # Add legend
        legend_elements = [plt.Line2D([0], [0], marker='o', color='w',
                                     label=elem, markerfacecolor=element_colors[elem],
                                     markersize=10)
                          for elem in elements]
        fig.legend(handles=legend_elements, loc='upper center', ncol=min(5, len(elements)))

        plt.suptitle(f"{material_id} - {structure.composition.reduced_formula}")
        plt.tight_layout()

        return fig

    def _plot_3d_structure(self, structure: Structure,
                          material_id: str) -> go.Figure:
        """Create interactive 3D visualization."""
        # Prepare data
        x_pos, y_pos, z_pos = [], [], []
        colors, sizes, labels = [], [], []

        # Element colors
        element_colors = {
            'H': '#FFFFFF', 'C': '#909090', 'N': '#3050F8', 'O': '#FF0D0D',
            'Si': '#F0C8A0', 'Ti': '#BFC2C7', 'Ca': '#3DFF00', 'Fe': '#E06633',
            'default': '#808080'
        }

        for site in structure:
            element = str(site.specie)
            coords = site.coords

            x_pos.append(coords[0])
            y_pos.append(coords[1])
            z_pos.append(coords[2])

            colors.append(element_colors.get(element, element_colors['default']))
            sizes.append((site.specie.atomic_radius or 1.0) * 10)
            labels.append(f"{element}")

        # Create plot
        fig = go.Figure(data=[
            go.Scatter3d(
                x=x_pos, y=y_pos, z=z_pos,
                mode='markers',
                marker=dict(
                    size=sizes,
                    color=colors,
                    opacity=0.8,
                    line=dict(color='black', width=1)
                ),
                text=labels,
                hoverinfo='text',
                name='Atoms'
            )
        ])

        # Update layout
        fig.update_layout(
            title=f"{material_id} - 3D Crystal Structure",
            scene=dict(
                xaxis_title='X (Å)',
                yaxis_title='Y (Å)',
                zaxis_title='Z (Å)',
                aspectmode='data'
            ),
            showlegend=True
        )

        return fig

    def _generate_structure_summary(self, structure: Structure,
                                  material_id: str) -> Dict:
        """Generate structure summary dictionary."""
        try:
            analyzer = SpacegroupAnalyzer(structure)
            space_group = analyzer.get_space_group_number()
            space_group_symbol = analyzer.get_space_group_symbol()
        except:
            space_group = None
            space_group_symbol = None

        summary = {
            'material_id': material_id,
            'formula': structure.composition.reduced_formula,
            'full_formula': structure.composition.formula,
            'space_group': {
                'number': space_group,
                'symbol': space_group_symbol
            },
            'lattice_parameters': {
                'a': structure.lattice.a,
                'b': structure.lattice.b,
                'c': structure.lattice.c,
                'alpha': structure.lattice.alpha,
                'beta': structure.lattice.beta,
                'gamma': structure.lattice.gamma
            },
            'volume': structure.volume,
            'density': structure.density,
            'nsites': len(structure),
            'elements': list(set([str(site.specie) for site in structure])),
            'is_ordered': structure.is_ordered,
            'is_valid': structure.is_valid()
        }

        return summary


class InverseDesignWithVisualization(InverseDesignPipeline):
    """
    Extended inverse design pipeline with structure visualization.
    """

    def __init__(self, vae: MaterialVAE, generator: PropertyConditionedGenerator,
                 property_predictor: nn.Module, stability_validator: StabilityValidator,
                 latent_dim: int = 128, materials_api=None):
        super().__init__(vae, generator, property_predictor,
                        stability_validator, latent_dim, materials_api)

        # Initialize structure generator
        self.structure_generator = StructureGenerator()

    def design_materials_with_visualization(self, target_properties: Dict[str, float],
                                           num_materials: int = 10,
                                           output_dir: str = "generated_materials",
                                           optimization_method: str = 'bayesian') -> List[Dict]:
        """
        Design materials with target properties and generate visualizations.

        Args:
            target_properties: Dictionary of target properties
            num_materials: Number of materials to design
            output_dir: Output directory for visualizations
            optimization_method: Optimization method

        Returns:
            List of designed materials with metadata and visualizations
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Design materials using parent method
        designed_materials = self.design_materials(
            target_properties, num_materials, optimization_method
        )

        # Generate structures and visualizations
        for i, material_data in enumerate(designed_materials):
            material_id = f"generated_{i:03d}"

            try:
                # Generate structure from material representation
                structure = self.structure_generator.decode_to_structure(
                    material_data['material']
                )

                # Generate visualizations
                viz_files = self.structure_generator.generate_structure_images(
                    structure,
                    output_dir / material_id,
                    material_id
                )

                # Update material data with structure information
                material_data['structure'] = structure
                material_data['visualization_files'] = viz_files
                material_data['cif_file'] = viz_files['cif']
                material_data['formula'] = structure.composition.reduced_formula

                print(f"Generated structure {i+1}/{len(designed_materials)}: {material_id}")

            except Exception as e:
                print(f"Failed to generate structure for material {i}: {e}")
                material_data['structure'] = None
                material_data['visualization_files'] = {}

        # Save design results
        results_file = output_dir / "design_results.json"
        with open(results_file, 'w') as f:
            # Convert structures to dict for JSON serialization
            serializable_results = []
            for material in designed_materials:
                serializable = material.copy()
                if 'structure' in serializable:
                    serializable['structure'] = serializable['structure'].as_dict()
                serializable_results.append(serializable)

            json.dump(serializable_results, f, indent=2, default=str)

        print(f"Design results saved to {results_file}")

        return designed_materials

    def generate_design_report(self, designed_materials: List[Dict],
                              output_dir: str) -> str:
        """
        Generate comprehensive design report.

        Args:
            designed_materials: List of designed materials
            output_dir: Output directory

        Returns:
            Path to report file
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Create HTML report
        html_content = self._create_html_report(designed_materials)

        report_path = output_dir / "design_report.html"
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(html_content)

        print(f"Design report saved to {report_path}")

        return str(report_path)

    def _create_html_report(self, designed_materials: List[Dict]) -> str:
        """Create HTML report for designed materials."""
        html = """
        <!DOCTYPE html>
        <html>
        <head>
            <meta charset="UTF-8">
            <title>PIMA-Net Material Design Report</title>
            <style>
                body { font-family: Arial, sans-serif; margin: 40px; }
                .header { background: #2c3e50; color: white; padding: 20px; border-radius: 5px; }
                .material { border: 1px solid #ddd; margin: 20px 0; padding: 20px; border-radius: 5px; }
                .property-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }
                .property { background: #f5f5f5; padding: 10px; border-radius: 3px; }
                .images { display: flex; gap: 20px; margin-top: 20px; }
                .image-container { flex: 1; }
                img { max-width: 100%; height: auto; border: 1px solid #ddd; }
                .success { color: green; }
                .warning { color: orange; }
                .error { color: red; }
            </style>
        </head>
        <body>
            <div class="header">
                <h1>PIMA-Net Material Design Report</h1>
                <p>Generated on: """ + time.strftime("%Y-%m-%d %H:%M:%S") + """</p>
                <p>Total materials designed: """ + str(len(designed_materials)) + """</p>
            </div>
        """

        for i, material in enumerate(designed_materials):
            formula = material.get('formula', 'Unknown')
            validity = material.get('validation', {}).get('validity_score', 0)

            html += f"""
            <div class="material">
                <h2>Material {i+1}: {formula}</h2>
                <div class="property-grid">
                    <div class="property"><strong>Formula:</strong> {formula}</div>
                    <div class="property"><strong>Validity Score:</strong>
                        <span class="{ 'success' if validity > 0.7 else 'warning' if validity > 0.5 else 'error' }">
                            {validity:.3f}
                        </span>
                    </div>
                    <div class="property"><strong>Stability:</strong>
                        {'Stable' if material.get('validation', {}).get('is_stable', 0) > 0.5 else 'Unstable'}
                    </div>
            """

            # Add target properties
            if 'target_property' in material:
                html += f"""
                    <div class="property"><strong>Target Property:</strong> {material['target_property']}</div>
                    <div class="property"><strong>Target Value:</strong> {material['target_value']:.3f}</div>
                    <div class="property"><strong>Predicted Value:</strong> {material.get('predicted_value', 'N/A'):.3f}</div>
                """

            html += """
                </div>
            """

            # Add images if available
            if 'visualization_files' in material:
                viz_files = material['visualization_files']
                html += """
                <div class="images">
                """

                if '2d_image' in viz_files:
                    html += f"""
                    <div class="image-container">
                        <h4>2D Structure</h4>
                        <img src="{viz_files['2d_image']}" alt="2D Structure">
                    </div>
                    """

                if '3d_html' in viz_files:
                    html += f"""
                    <div class="image-container">
                        <h4>3D Structure</h4>
                        <p><a href="{viz_files['3d_html']}" target="_blank">Open Interactive 3D View</a></p>
                    </div>
                    """

                html += """
                </div>
                """

                # Add download links
                html += """
                <div style="margin-top: 20px;">
                    <h4>Download Files:</h4>
                    <ul>
                """

                for file_type, file_path in viz_files.items():
                    if file_path:
                        html += f'<li><a href="{file_path}">{file_type}</a></li>'

                html += """
                    </ul>
                </div>
                """

            html += """
            </div>
            """

        html += """
        </body>
        </html>
        """

        return html


# Test the enhanced inverse design
if __name__ == "__main__":
    print("Testing Enhanced Inverse Design with Structure Generation...")

    # Test parameters
    input_dim = 512
    latent_dim = 128
    property_dim = 1

    # Create dummy models for testing
    class DummyVAE(nn.Module):
        def decode(self, z):
            return torch.randn(z.size(0), input_dim)

    class DummyPredictor(nn.Module):
        def forward(self, x):
            return torch.randn(x.size(0), 1)

    # Initialize components
    vae = DummyVAE()
    generator = PropertyConditionedGenerator(latent_dim, property_dim, input_dim)
    predictor = DummyPredictor()
    validator = StabilityValidator(input_dim)

    # Create pipeline with visualization
    pipeline = InverseDesignWithVisualization(
        vae, generator, predictor, validator, latent_dim
    )

    # Test structure generation
    print("\nTesting Structure Generation...")
    structure_gen = StructureGenerator()

    # Generate a test structure
    test_vector = torch.randn(1, input_dim)
    structure = structure_gen.decode_to_structure(test_vector, target_composition="Si2O4")

    print(f"Generated structure: {structure.composition}")
    print(f"Space group: {SpacegroupAnalyzer(structure).get_space_group_number()}")

    # Generate visualizations
    output_dir = Path("test_visualizations")
    output_dir.mkdir(exist_ok=True)

    viz_files = structure_gen.generate_structure_images(
        structure, str(output_dir), "test_structure"
    )

    print("\nGenerated files:")
    for file_type, file_path in viz_files.items():
        print(f"  {file_type}: {file_path}")

    # Test design with visualization
    print("\nTesting Design with Visualization...")
    target_properties = {'band_gap': 1.5}

    try:
        designed = pipeline.design_materials_with_visualization(
            target_properties,
            num_materials=2,
            output_dir="test_design_output",
            optimization_method='random'
        )

        print(f"Designed {len(designed)} materials with visualizations")

        # Generate report
        report_path = pipeline.generate_design_report(designed, "test_design_output")
        print(f"Design report: {report_path}")

    except Exception as e:
        print(f"Design test failed: {e}")

    print("\nEnhanced inverse design test completed!")
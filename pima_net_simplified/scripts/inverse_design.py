#!/usr/bin/env python3
"""
Inverse Design Script for PIMA-Net

This script implements the inverse design pipeline:
1. Load trained PIMA-Net model
2. Design materials with target properties
3. Generate crystal structures
4. Create visualizations
5. Save results

Usage:
python inverse_design.py --target "band_gap:1.5" --num_samples 10 --visualize true
"""

import argparse
import sys
from pathlib import Path
import torch
import json
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
project_root = Path(__file__).parent.parent
sys.path.append(str(project_root))

from models.inverse_design import InverseDesignWithVisualization
from models.pima_net_simple import PIMANet
from models.physics_modules import ThermodynamicStability
import matplotlib.pyplot as plt
import pandas as pd


def load_model(checkpoint_path: str, device: str = "cuda"):
    """
    Load trained PIMA-Net model.

    Args:
        checkpoint_path: Path to model checkpoint
        device: Device to load model on

    Returns:
        Loaded model and configuration
    """
    print(f"Loading model from {checkpoint_path}...")

    checkpoint = torch.load(checkpoint_path, map_location=device)
    config = checkpoint.get("config", {})

    # Create model
    model = PIMANet(
        modal_dims=config.get("model", {}).get("modal_dims", {"hrtem": 1, "saed": 1, "crystal_graph": 92}),
        num_properties=config.get("model", {}).get("num_properties", 2),
        hidden_dim=config.get("model", {}).get("hidden_dim", 512),
        dropout=config.get("model", {}).get("dropout", 0.1),
        uncertainty=config.get("model", {}).get("uncertainty", True),
        physics_constraints=config.get("model", {}).get("physics_constraints", True)
    )

    # Load weights
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    print(f"Model loaded successfully")
    return model, config


def parse_target_properties(target_str: str) -> dict:
    """
    Parse target properties string.

    Args:
        target_str: String like "band_gap:1.5" or "formation_energy:-0.1,band_gap:1.2-1.5"

    Returns:
        Dictionary of target properties
    """
    properties = {}

    if not target_str:
        return properties

    # Split by commas for multiple properties
    items = target_str.split(",")

    for item in items:
        if ":" in item:
            key, value = item.split(":", 1)
            key = key.strip()

            # Parse value
            if "-" in value:
                # Range value
                try:
                    min_val, max_val = map(float, value.split("-"))
                    properties[key] = {"min": min_val, "max": max_val, "type": "range"}
                except:
                    properties[key] = {"value": value.strip(), "type": "exact"}
            else:
                # Single value
                try:
                    properties[key] = {"value": float(value), "type": "exact"}
                except:
                    properties[key] = {"value": value.strip(), "type": "exact"}

    return properties


def design_materials(target_properties: dict, model, config: dict,
                    num_samples: int = 10, output_dir: str = "generated_materials",
                    device: str = "cuda"):
    """
    Design materials with target properties.

    Args:
        target_properties: Dictionary of target properties
        model: Trained PIMA-Net model
        config: Model configuration
        num_samples: Number of materials to design
        output_dir: Output directory
        device: Device to use

    Returns:
        List of designed materials
    """
    print(f"Designing materials with target properties: {target_properties}")

    # Create output directory
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Create dummy components for inverse design pipeline
    # In practice, these would be trained components
    from models.inverse_design import (
        MaterialVAE, PropertyConditionedGenerator, StabilityValidator
    )

    # Get dimensions from config
    input_dim = 512  # Default, should match training
    latent_dim = config.get("model", {}).get("latent_dim", 128)
    property_dim = len(target_properties) if target_properties else 1

    # Create dummy models (in practice, load trained ones)
    class DummyVAE(MaterialVAE):
        def __init__(self):
            super().__init__(input_dim, latent_dim)

    class DummyGenerator(PropertyConditionedGenerator):
        def __init__(self):
            super().__init__(latent_dim, property_dim, input_dim)

    class DummyPredictor(torch.nn.Module):
        def forward(self, x):
            # Simple predictor - in practice, use trained property predictor
            return torch.randn(x.size(0), property_dim)

    # Initialize pipeline
    vae = DummyVAE()
    generator = DummyGenerator()
    predictor = DummyPredictor()
    validator = StabilityValidator(input_dim)

    pipeline = InverseDesignWithVisualization(
        vae, generator, predictor, validator, latent_dim
    )

    # Convert target properties to format expected by pipeline
    pipeline_targets = {}
    for key, spec in target_properties.items():
        if spec["type"] == "exact":
            pipeline_targets[key] = spec["value"]
        elif spec["type"] == "range":
            # Use midpoint of range
            pipeline_targets[key] = (spec["min"] + spec["max"]) / 2

    # Design materials
    designed_materials = pipeline.design_materials_with_visualization(
        target_properties=pipeline_targets,
        num_materials=num_samples,
        output_dir=str(output_dir),
        optimization_method="bayesian"
    )

    # Generate design report
    report_path = pipeline.generate_design_report(designed_materials, str(output_dir))
    print(f"Design report saved to {report_path}")

    return designed_materials


def analyze_results(designed_materials: list, output_dir: str):
    """
    Analyze and summarize design results.

    Args:
        designed_materials: List of designed materials
        output_dir: Output directory
    """
    output_dir = Path(output_dir)

    # Extract relevant information
    results = []

    for i, material in enumerate(designed_materials):
        result = {
            "material_id": f"generated_{i:03d}",
            "formula": material.get("formula", "Unknown"),
            "validity_score": material.get("validation", {}).get("validity_score", 0),
            "is_stable": material.get("validation", {}).get("is_stable", 0) > 0.5,
        }

        # Add target properties if available
        if "target_property" in material:
            result["target_property"] = material["target_property"]
            result["target_value"] = material["target_value"]
            result["predicted_value"] = material.get("predicted_value")

        # Add structure information if available
        if "structure" in material and material["structure"]:
            structure = material["structure"]
            result["space_group"] = structure.get_space_group_info()[0]
            result["volume"] = structure.volume
            result["density"] = structure.density

        results.append(result)

    # Create DataFrame
    df = pd.DataFrame(results)

    # Save to CSV
    csv_path = output_dir / "design_summary.csv"
    df.to_csv(csv_path, index=False)

    # Generate statistics
    stats = {
        "total_designed": len(df),
        "success_rate": (df["validity_score"] > 0.5).mean(),
        "stable_rate": df["is_stable"].mean(),
        "avg_validity": df["validity_score"].mean(),
    }

    # Save statistics
    stats_path = output_dir / "design_stats.json"
    with open(stats_path, "w") as f:
        json.dump(stats, f, indent=2)

    print("\nDesign Results Summary:")
    print(f"Total materials designed: {stats['total_designed']}")
    print(f"Success rate (validity > 0.5): {stats['success_rate']:.1%}")
    print(f"Stable materials: {stats['stable_rate']:.1%}")
    print(f"Average validity score: {stats['avg_validity']:.3f}")

    # Print top materials
    print("\nTop 5 materials by validity score:")
    top_materials = df.nlargest(5, "validity_score")
    for _, row in top_materials.iterrows():
        print(f"  {row['material_id']}: {row['formula']} (validity: {row['validity_score']:.3f})")


def visualize_design_space(designed_materials: list, output_dir: str):
    """
    Visualize design space and results.

    Args:
        designed_materials: List of designed materials
        output_dir: Output directory
    """
    output_dir = Path(output_dir)

    # Extract data for visualization
    validity_scores = []
    formulas = []

    for material in designed_materials:
        validity_scores.append(material.get("validation", {}).get("validity_score", 0))
        formulas.append(material.get("formula", "Unknown"))

    # Create visualization
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Plot 1: Validity score distribution
    axes[0].hist(validity_scores, bins=20, edgecolor='black', alpha=0.7)
    axes[0].axvline(x=0.5, color='red', linestyle='--', label='Threshold (0.5)')
    axes[0].set_xlabel('Validity Score')
    axes[0].set_ylabel('Count')
    axes[0].set_title('Validity Score Distribution')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    # Plot 2: Top materials
    top_indices = sorted(range(len(validity_scores)),
                        key=lambda i: validity_scores[i],
                        reverse=True)[:10]

    top_scores = [validity_scores[i] for i in top_indices]
    top_formulas = [formulas[i] for i in top_indices]

    axes[1].barh(range(len(top_scores)), top_scores)
    axes[1].set_yticks(range(len(top_scores)))
    axes[1].set_yticklabels(top_formulas, fontsize=8)
    axes[1].set_xlabel('Validity Score')
    axes[1].set_title('Top 10 Materials')
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()

    # Save figure
    fig_path = output_dir / "design_visualization.png"
    plt.savefig(fig_path, dpi=300, bbox_inches='tight')
    plt.close(fig)

    print(f"Design visualization saved to {fig_path}")


def main():
    parser = argparse.ArgumentParser(description="Inverse material design with PIMA-Net")
    parser.add_argument("--checkpoint", type=str, default="checkpoints/best_model.pth",
                       help="Path to model checkpoint")
    parser.add_argument("--target", type=str, required=True,
                       help="Target properties (e.g., 'band_gap:1.5' or 'formation_energy:-0.1,band_gap:1.2-1.5')")
    parser.add_argument("--num_samples", type=int, default=10,
                       help="Number of materials to design")
    parser.add_argument("--output_dir", type=str, default="generated_materials",
                       help="Output directory")
    parser.add_argument("--visualize", type=bool, default=True,
                       help="Generate visualizations")
    parser.add_argument("--device", type=str, default="cuda",
                       choices=["cuda", "cpu", "mps"],
                       help="Device to use")

    args = parser.parse_args()

    # Set device
    device = torch.device(args.device if torch.cuda.is_available() and args.device == "cuda" else "cpu")
    print(f"Using device: {device}")

    # Parse target properties
    target_properties = parse_target_properties(args.target)

    if not target_properties:
        print("Error: No valid target properties specified")
        return

    # Load model
    try:
        model, config = load_model(args.checkpoint, device)
    except Exception as e:
        print(f"Error loading model: {e}")
        print("Using dummy model for demonstration...")
        model, config = None, {}

    # Design materials
    designed_materials = design_materials(
        target_properties=target_properties,
        model=model,
        config=config,
        num_samples=args.num_samples,
        output_dir=args.output_dir,
        device=device
    )

    # Analyze results
    analyze_results(designed_materials, args.output_dir)

    # Generate visualizations if requested
    if args.visualize:
        visualize_design_space(designed_materials, args.output_dir)

    print(f"\nInverse design completed. Results saved to {args.output_dir}")


if __name__ == "__main__":
    main()
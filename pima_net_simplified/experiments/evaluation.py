"""
Comprehensive Evaluation Framework for Material Property Prediction

This module implements:
1. Performance metrics and statistical analysis
2. Ablation studies and model comparisons
3. Cross-dataset generalization tests
4. Uncertainty calibration analysis
5. Visualization and reporting utilities
"""

import torch
import torch.nn as nn
import numpy as np
import pandas as pd
from typing import Dict, List, Tuple, Optional, Union, Any
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
import json
import pickle
from pathlib import Path
from datetime import datetime
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.calibration import calibration_curve


class PerformanceMetrics:
    """
    Comprehensive performance metrics for material property prediction.
    """
    def __init__(self):
        self.metrics = {}
        self.predictions = {}
        self.targets = {}

    def compute_regression_metrics(self, predictions: torch.Tensor,
                                   targets: torch.Tensor,
                                   prefix: str = '') -> Dict[str, float]:
        """
        Compute regression metrics.

        Args:
            predictions: Predicted values
            targets: Ground truth values
            prefix: Prefix for metric names

        Returns:
            metrics_dict: Dictionary of regression metrics
        """
        predictions_np = predictions.cpu().numpy().flatten()
        targets_np = targets.cpu().numpy().flatten()

        metrics = {
            f'{prefix}mae': mean_absolute_error(targets_np, predictions_np),
            f'{prefix}rmse': np.sqrt(mean_squared_error(targets_np, predictions_np)),
            f'{prefix}mse': mean_squared_error(targets_np, predictions_np),
            f'{prefix}r2': r2_score(targets_np, predictions_np),
            f'{prefix}max_error': np.max(np.abs(predictions_np - targets_np)),
            f'{prefix}median_ae': np.median(np.abs(predictions_np - targets_np)),
        }

        # Percent errors
        abs_errors = np.abs(predictions_np - targets_np)
        abs_targets = np.abs(targets_np)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            percent_errors = np.where(abs_targets > 0, abs_errors / abs_targets, 0)

        metrics.update({
            f'{prefix}mape': np.mean(percent_errors) * 100,
            f'{prefix}mdape': np.median(percent_errors) * 100,
            f'{prefix}smape': 100 * np.mean(2 * abs_errors / (np.abs(predictions_np) + np.abs(targets_np))),
        })

        # Statistical tests
        if len(predictions_np) > 1:
            try:
                pearson_r, pearson_p = stats.pearsonr(predictions_np, targets_np)
                spearman_r, spearman_p = stats.spearmanr(predictions_np, targets_np)
                metrics.update({
                    f'{prefix}pearson_r': pearson_r,
                    f'{prefix}pearson_p': pearson_p,
                    f'{prefix}spearman_r': spearman_r,
                    f'{prefix}spearman_p': spearman_p,
                })
            except:
                pass

        return metrics

    def compute_uncertainty_metrics(self, predictions_mean: torch.Tensor,
                                    predictions_std: torch.Tensor,
                                    targets: torch.Tensor) -> Dict[str, float]:
        """
        Compute uncertainty quantification metrics.

        Args:
            predictions_mean: Predicted mean values
            predictions_std: Predicted standard deviations
            targets: Ground truth values

        Returns:
            uncertainty_metrics: Dictionary of uncertainty metrics
        """
        mean_np = predictions_mean.cpu().numpy().flatten()
        std_np = predictions_std.cpu().numpy().flatten()
        targets_np = targets.cpu().numpy().flatten()

        # Normalized negative log likelihood
        nll = 0.5 * np.log(2 * np.pi * std_np**2) + 0.5 * ((targets_np - mean_np)**2) / (std_np**2)
        nll = np.mean(nll)

        # Calibration metrics
        z_scores = (targets_np - mean_np) / std_np
        calibration_error = np.mean(np.abs(z_scores))

        # Prediction interval coverage
        coverage_95 = np.mean(
            (targets_np >= mean_np - 1.96 * std_np) &
            (targets_np <= mean_np + 1.96 * std_np)
        )
        coverage_90 = np.mean(
            (targets_np >= mean_np - 1.645 * std_np) &
            (targets_np <= mean_np + 1.645 * std_np)
        )

        # Sharpness (average prediction interval width)
        sharpness_95 = np.mean(2 * 1.96 * std_np)
        sharpness_90 = np.mean(2 * 1.645 * std_np)

        return {
            'nll': nll,
            'calibration_error': calibration_error,
            'coverage_95': coverage_95,
            'coverage_90': coverage_90,
            'sharpness_95': sharpness_95,
            'sharpness_90': sharpness_90,
            'z_score_mean': np.mean(z_scores),
            'z_score_std': np.std(z_scores),
        }

    def compute_calibration_metrics(self, predicted_probs: torch.Tensor,
                                    true_labels: torch.Tensor,
                                    num_bins: int = 10) -> Dict[str, Any]:
        """
        Compute calibration metrics for classification.

        Args:
            predicted_probs: Predicted probabilities
            true_labels: True labels
            num_bins: Number of calibration bins

        Returns:
            calibration_metrics: Dictionary of calibration metrics
        """
        probs_np = predicted_probs.cpu().numpy().flatten()
        labels_np = true_labels.cpu().numpy().flatten()

        # Compute calibration curve
        prob_true, prob_pred = calibration_curve(labels_np, probs_np, n_bins=num_bins)

        # Expected Calibration Error (ECE)
        bin_boundaries = np.linspace(0, 1, num_bins + 1)
        bin_indices = np.digitize(probs_np, bin_boundaries[1:-1])
        bin_sums = np.bincount(bin_indices, minlength=num_bins + 1)
        bin_sums = bin_sums[1:]  # Remove underflow bin

        ece = 0.0
        mce = 0.0
        for i in range(num_bins):
            if bin_sums[i] > 0:
                bin_probs = probs_np[bin_indices == i]
                bin_labels = labels_np[bin_indices == i]
                avg_prob = np.mean(bin_probs)
                avg_label = np.mean(bin_labels)
                ece += (bin_sums[i] / len(probs_np)) * np.abs(avg_prob - avg_label)
                mce = max(mce, np.abs(avg_prob - avg_label))

        # Maximum Calibration Error (MCE) already computed
        # Reliability diagram data
        reliability_data = {
            'prob_true': prob_true,
            'prob_pred': prob_pred,
            'bin_boundaries': bin_boundaries,
            'bin_counts': bin_sums,
        }

        return {
            'ece': ece,
            'mce': mce,
            'reliability_diagram': reliability_data,
            'brier_score': np.mean((probs_np - labels_np)**2),
        }

    def update(self, predictions: Dict[str, torch.Tensor],
               targets: Dict[str, torch.Tensor]):
        """
        Update metrics with new predictions and targets.

        Args:
            predictions: Dictionary of model predictions
            targets: Dictionary of ground truth values
        """
        for key in predictions:
            if key not in self.predictions:
                self.predictions[key] = []
                self.targets[key] = []

            self.predictions[key].append(predictions[key].cpu())
            if key in targets:
                self.targets[key].append(targets[key].cpu())

    def aggregate(self) -> Dict[str, Dict[str, float]]:
        """
        Aggregate all collected predictions and compute final metrics.

        Returns:
            aggregated_metrics: Dictionary of aggregated metrics
        """
        aggregated_metrics = {}

        for key in self.predictions:
            if key in self.targets and self.targets[key]:
                # Concatenate all predictions and targets
                pred_tensor = torch.cat(self.predictions[key], dim=0)
                target_tensor = torch.cat(self.targets[key], dim=0)

                # Compute regression metrics
                if 'mean' in key:
                    base_key = key.replace('_mean', '')
                    metrics = self.compute_regression_metrics(pred_tensor, target_tensor, prefix=f'{base_key}_')

                    # Check if uncertainty metrics available
                    var_key = key.replace('mean', 'variance')
                    if var_key in self.predictions:
                        var_tensor = torch.cat(self.predictions[var_key], dim=0)
                        std_tensor = torch.sqrt(var_tensor)
                        uncertainty_metrics = self.compute_uncertainty_metrics(
                            pred_tensor, std_tensor, target_tensor
                        )
                        metrics.update({f'{base_key}_{k}': v for k, v in uncertainty_metrics.items()})

                    aggregated_metrics[base_key] = metrics
                else:
                    # Regular prediction
                    metrics = self.compute_regression_metrics(pred_tensor, target_tensor, prefix=f'{key}_')
                    aggregated_metrics[key] = metrics

        return aggregated_metrics

    def save_results(self, filepath: str, additional_info: Optional[Dict] = None):
        """
        Save evaluation results to file.

        Args:
            filepath: Path to save results
            additional_info: Additional information to save
        """
        results = {
            'metrics': self.aggregate(),
            'predictions': {k: torch.cat(v, dim=0).numpy().tolist()
                           for k, v in self.predictions.items()},
            'targets': {k: torch.cat(v, dim=0).numpy().tolist()
                       for k, v in self.targets.items()},
            'timestamp': datetime.now().isoformat(),
        }

        if additional_info:
            results.update(additional_info)

        # Save as JSON
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2, default=str)

        print(f"Results saved to {filepath}")


class AblationStudy:
    """
    Conduct ablation studies to evaluate model components.
    """
    def __init__(self, base_model: nn.Module, train_loader, val_loader,
                 test_loader, device: str = 'cuda'):
        self.base_model = base_model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.test_loader = test_loader
        self.device = device
        self.study_results = {}

    def create_ablation_variants(self) -> Dict[str, nn.Module]:
        """
        Create model variants for ablation study.

        Returns:
            variants: Dictionary of model variants
        """
        variants = {
            'full_model': self.base_model,
        }

        # Create variants by removing/modifying components
        # This is model-specific and should be customized

        return variants

    def run_ablation_study(self, variants: Dict[str, nn.Module],
                           num_epochs: int = 50) -> Dict[str, Dict]:
        """
        Run ablation study with all variants.

        Args:
            variants: Dictionary of model variants
            num_epochs: Number of training epochs per variant

        Returns:
            study_results: Results of ablation study
        """
        study_results = {}

        for variant_name, variant_model in variants.items():
            print(f"\nRunning ablation study for: {variant_name}")

            # Train variant
            train_metrics = self._train_variant(variant_model, num_epochs)

            # Evaluate on test set
            test_metrics = self._evaluate_variant(variant_model)

            # Store results
            study_results[variant_name] = {
                'train_metrics': train_metrics,
                'test_metrics': test_metrics,
                'model_params': sum(p.numel() for p in variant_model.parameters()),
                'trainable_params': sum(p.numel() for p in variant_model.parameters()
                                       if p.requires_grad),
            }

        self.study_results = study_results
        return study_results

    def _train_variant(self, model: nn.Module, num_epochs: int) -> Dict:
        """Train a single model variant."""
        # Simplified training - implement full training loop as needed
        model = model.to(self.device)
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()

        train_metrics = {'loss': []}

        for epoch in range(num_epochs):
            model.train()
            epoch_loss = 0.0

            for batch in self.train_loader:
                # Forward pass
                predictions = model(batch)
                loss = criterion(predictions, batch.targets)

                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                epoch_loss += loss.item()

            train_metrics['loss'].append(epoch_loss / len(self.train_loader))

        return train_metrics

    def _evaluate_variant(self, model: nn.Module) -> Dict:
        """Evaluate a single model variant."""
        model.eval()
        metrics_calculator = PerformanceMetrics()

        with torch.no_grad():
            for batch in self.test_loader:
                batch = batch.to(self.device)
                predictions = model(batch)
                metrics_calculator.update(
                    {'predictions': predictions},
                    {'targets': batch.targets}
                )

        return metrics_calculator.aggregate()

    def analyze_ablation_results(self) -> pd.DataFrame:
        """
        Analyze and summarize ablation study results.

        Returns:
            summary_df: DataFrame with ablation study summary
        """
        if not self.study_results:
            raise ValueError("No ablation study results available. Run study first.")

        rows = []
        for variant_name, results in self.study_results.items():
            test_metrics = results['test_metrics']

            # Extract key metrics (customize based on your metrics)
            row = {
                'variant': variant_name,
                'params': results['model_params'],
                'trainable_params': results['trainable_params'],
            }

            # Add metrics
            for metric_name, metric_value in test_metrics.items():
                if isinstance(metric_value, dict):
                    for sub_metric, sub_value in metric_value.items():
                        row[f'{metric_name}_{sub_metric}'] = sub_value
                else:
                    row[metric_name] = metric_value

            rows.append(row)

        df = pd.DataFrame(rows)
        return df

    def plot_ablation_results(self, save_path: Optional[str] = None):
        """
        Plot ablation study results.

        Args:
            save_path: Optional path to save plot
        """
        if not self.study_results:
            raise ValueError("No ablation study results available.")

        df = self.analyze_ablation_results()

        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Plot 1: Model size vs performance
        if 'mae' in df.columns:
            axes[0, 0].scatter(df['params'], df['mae'])
            axes[0, 0].set_xlabel('Number of Parameters')
            axes[0, 0].set_ylabel('MAE')
            axes[0, 0].set_title('Model Size vs Performance')
            for i, row in df.iterrows():
                axes[0, 0].annotate(row['variant'], (row['params'], row['mae']))

        # Plot 2: Performance comparison
        variants = df['variant'].tolist()
        if 'mae' in df.columns:
            axes[0, 1].bar(variants, df['mae'])
            axes[0, 1].set_ylabel('MAE')
            axes[0, 1].set_title('MAE Comparison')
            axes[0, 1].tick_params(axis='x', rotation=45)

        # Plot 3: Training loss curves
        if 'full_model' in self.study_results:
            full_train_loss = self.study_results['full_model']['train_metrics']['loss']
            axes[1, 0].plot(full_train_loss, label='Full Model')
            axes[1, 0].set_xlabel('Epoch')
            axes[1, 0].set_ylabel('Training Loss')
            axes[1, 0].set_title('Training Loss Curves')
            axes[1, 0].legend()

        # Plot 4: Parameter efficiency
        if 'mae' in df.columns:
            efficiency = df['params'] / df['mae']
            axes[1, 1].bar(variants, efficiency)
            axes[1, 1].set_ylabel('Parameters / MAE')
            axes[1, 1].set_title('Parameter Efficiency')
            axes[1, 1].tick_params(axis='x', rotation=45)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Ablation plot saved to {save_path}")

        plt.show()


class CrossDatasetEvaluation:
    """
    Evaluate model generalization across different datasets.
    """
    def __init__(self, model: nn.Module, datasets: Dict[str, Any],
                 device: str = 'cuda'):
        self.model = model
        self.datasets = datasets
        self.device = device
        self.evaluation_results = {}

    def evaluate_cross_dataset(self, train_dataset: str,
                               test_datasets: List[str]) -> Dict[str, Dict]:
        """
        Evaluate model trained on one dataset and tested on others.

        Args:
            train_dataset: Name of training dataset
            test_datasets: List of test dataset names

        Returns:
            cross_dataset_results: Evaluation results
        """
        cross_dataset_results = {}

        # Train on source dataset
        print(f"Training on {train_dataset}...")
        trained_model = self._train_on_dataset(train_dataset)

        # Evaluate on all test datasets
        for test_dataset in test_datasets:
            print(f"Evaluating on {test_dataset}...")
            metrics = self._evaluate_on_dataset(trained_model, test_dataset)

            cross_dataset_results[f"{train_dataset}_to_{test_dataset}"] = {
                'train_dataset': train_dataset,
                'test_dataset': test_dataset,
                'metrics': metrics,
            }

        self.evaluation_results = cross_dataset_results
        return cross_dataset_results

    def _train_on_dataset(self, dataset_name: str) -> nn.Module:
        """Train model on a specific dataset."""
        # Simplified training - implement full training as needed
        dataset = self.datasets[dataset_name]
        model = self.model.__class__()  # Create new instance
        model = model.to(self.device)

        # Training loop
        optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.MSELoss()

        for epoch in range(50):  # Short training for evaluation
            model.train()
            for batch in dataset['train_loader']:
                batch = batch.to(self.device)
                predictions = model(batch)
                loss = criterion(predictions, batch.targets)

                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        return model

    def _evaluate_on_dataset(self, model: nn.Module,
                             dataset_name: str) -> Dict:
        """Evaluate model on a specific dataset."""
        dataset = self.datasets[dataset_name]
        model.eval()
        metrics_calculator = PerformanceMetrics()

        with torch.no_grad():
            for batch in dataset['test_loader']:
                batch = batch.to(self.device)
                predictions = model(batch)
                metrics_calculator.update(
                    {'predictions': predictions},
                    {'targets': batch.targets}
                )

        return metrics_calculator.aggregate()

    def analyze_transfer_learning(self) -> pd.DataFrame:
        """
        Analyze transfer learning performance.

        Returns:
            transfer_df: DataFrame with transfer learning analysis
        """
        if not self.evaluation_results:
            raise ValueError("No cross-dataset evaluation results available.")

        rows = []
        for exp_name, results in self.evaluation_results.items():
            metrics = results['metrics']

            row = {
                'experiment': exp_name,
                'train_dataset': results['train_dataset'],
                'test_dataset': results['test_dataset'],
            }

            # Add metrics
            for metric_name, metric_value in metrics.items():
                if isinstance(metric_value, dict):
                    for sub_metric, sub_value in metric_value.items():
                        row[f'{metric_name}_{sub_metric}'] = sub_value
                else:
                    row[metric_name] = metric_value

            rows.append(row)

        df = pd.DataFrame(rows)
        return df

    def plot_generalization_matrix(self, save_path: Optional[str] = None):
        """
        Plot generalization matrix across datasets.

        Args:
            save_path: Optional path to save plot
        """
        if not self.evaluation_results:
            raise ValueError("No cross-dataset evaluation results available.")

        df = self.analyze_transfer_learning()

        # Create generalization matrix
        train_datasets = sorted(df['train_dataset'].unique())
        test_datasets = sorted(df['test_dataset'].unique())

        # Use MAE as performance metric
        performance_matrix = np.zeros((len(train_datasets), len(test_datasets)))

        for i, train_ds in enumerate(train_datasets):
            for j, test_ds in enumerate(test_datasets):
                exp_name = f"{train_ds}_to_{test_ds}"
                if exp_name in self.evaluation_results:
                    metrics = self.evaluation_results[exp_name]['metrics']
                    # Get MAE from metrics (adjust based on your metric structure)
                    if 'mae' in metrics:
                        performance_matrix[i, j] = metrics['mae']
                    elif isinstance(metrics, dict) and any('mae' in k for k in metrics.keys()):
                        # Find MAE in nested metrics
                        for key, value in metrics.items():
                            if isinstance(value, dict) and 'mae' in value:
                                performance_matrix[i, j] = value['mae']
                                break

        # Plot heatmap
        plt.figure(figsize=(10, 8))
        sns.heatmap(performance_matrix, annot=True, fmt='.3f',
                    xticklabels=test_datasets, yticklabels=train_datasets,
                    cmap='YlOrRd_r')
        plt.title('Cross-Dataset Generalization Matrix (MAE)')
        plt.xlabel('Test Dataset')
        plt.ylabel('Training Dataset')
        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Generalization matrix saved to {save_path}")

        plt.show()


class UncertaintyAnalysis:
    """
    Analyze uncertainty quantification performance.
    """
    def __init__(self, predictions: Dict[str, torch.Tensor],
                 targets: torch.Tensor):
        self.predictions = predictions
        self.targets = targets
        self.analysis_results = {}

    def analyze_uncertainty(self) -> Dict[str, Any]:
        """
        Comprehensive uncertainty analysis.

        Returns:
            analysis_results: Dictionary of uncertainty analysis results
        """
        analysis = {}

        # Check if uncertainty estimates are available
        if 'mean' in self.predictions and 'variance' in self.predictions:
            mean = self.predictions['mean']
            variance = self.predictions['variance']
            std = torch.sqrt(variance)

            # Basic uncertainty metrics
            metrics_calculator = PerformanceMetrics()
            uncertainty_metrics = metrics_calculator.compute_uncertainty_metrics(
                mean, std, self.targets
            )
            analysis['uncertainty_metrics'] = uncertainty_metrics

            # Calibration analysis
            analysis['calibration'] = self._analyze_calibration(mean, std)

            # Sharpness-reliability analysis
            analysis['sharpness_reliability'] = self._analyze_sharpness_reliability(mean, std)

            # Error vs uncertainty correlation
            analysis['error_uncertainty_correlation'] = self._analyze_error_uncertainty_correlation(mean, std)

        return analysis

    def _analyze_calibration(self, mean: torch.Tensor,
                             std: torch.Tensor) -> Dict[str, Any]:
        """Analyze calibration of uncertainty estimates."""
        mean_np = mean.cpu().numpy().flatten()
        std_np = std.cpu().numpy().flatten()
        targets_np = self.targets.cpu().numpy().flatten()

        # Compute calibration curve for prediction intervals
        confidence_levels = np.linspace(0.1, 0.9, 9)
        empirical_coverage = []
        expected_coverage = []

        for alpha in confidence_levels:
            # Prediction interval
            z_score = stats.norm.ppf(1 - alpha/2)
            lower = mean_np - z_score * std_np
            upper = mean_np + z_score * std_np

            # Empirical coverage
            coverage = np.mean((targets_np >= lower) & (targets_np <= upper))
            empirical_coverage.append(coverage)
            expected_coverage.append(1 - alpha)

        # Compute calibration error
        calibration_error = np.mean(np.abs(np.array(empirical_coverage) - np.array(expected_coverage)))

        return {
            'confidence_levels': confidence_levels.tolist(),
            'empirical_coverage': empirical_coverage,
            'expected_coverage': expected_coverage,
            'calibration_error': calibration_error,
        }

    def _analyze_sharpness_reliability(self, mean: torch.Tensor,
                                       std: torch.Tensor) -> Dict[str, Any]:
        """Analyze sharpness-reliability trade-off."""
        mean_np = mean.cpu().numpy().flatten()
        std_np = std.cpu().numpy().flatten()
        targets_np = self.targets.cpu().numpy().flatten()

        # Sharpness (inverse of average prediction interval width)
        sharpness = 1.0 / np.mean(2 * 1.96 * std_np)

        # Reliability (calibration)
        z_scores = (targets_np - mean_np) / std_np
        reliability = 1.0 / (1.0 + np.mean(np.abs(z_scores)))

        return {
            'sharpness': sharpness,
            'reliability': reliability,
            'sharpness_reliability_score': sharpness * reliability,
        }

    def _analyze_error_uncertainty_correlation(self, mean: torch.Tensor,
                                               std: torch.Tensor) -> Dict[str, Any]:
        """Analyze correlation between prediction error and uncertainty."""
        mean_np = mean.cpu().numpy().flatten()
        std_np = std.cpu().numpy().flatten()
        targets_np = self.targets.cpu().numpy().flatten()

        errors = np.abs(mean_np - targets_np)

        # Compute correlation
        if len(errors) > 1:
            try:
                pearson_r, pearson_p = stats.pearsonr(errors, std_np)
                spearman_r, spearman_p = stats.spearmanr(errors, std_np)
            except:
                pearson_r = pearson_p = spearman_r = spearman_p = np.nan
        else:
            pearson_r = pearson_p = spearman_r = spearman_p = np.nan

        # Bin analysis
        num_bins = 10
        bin_edges = np.percentile(std_np, np.linspace(0, 100, num_bins + 1))
        bin_errors = []
        bin_uncertainties = []

        for i in range(num_bins):
            mask = (std_np >= bin_edges[i]) & (std_np <= bin_edges[i+1])
            if np.sum(mask) > 0:
                bin_errors.append(np.mean(errors[mask]))
                bin_uncertainties.append(np.mean(std_np[mask]))

        return {
            'pearson_r': pearson_r,
            'pearson_p': pearson_p,
            'spearman_r': spearman_r,
            'spearman_p': spearman_p,
            'bin_errors': bin_errors,
            'bin_uncertainties': bin_uncertainties,
        }

    def plot_uncertainty_analysis(self, save_path: Optional[str] = None):
        """
        Plot uncertainty analysis results.

        Args:
            save_path: Optional path to save plots
        """
        if not self.analysis_results:
            self.analysis_results = self.analyze_uncertainty()

        analysis = self.analysis_results

        # Create subplots
        fig, axes = plt.subplots(2, 2, figsize=(12, 10))

        # Plot 1: Calibration curve
        if 'calibration' in analysis:
            calib = analysis['calibration']
            axes[0, 0].plot(calib['expected_coverage'], calib['empirical_coverage'],
                           'o-', label='Calibration Curve')
            axes[0, 0].plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
            axes[0, 0].set_xlabel('Expected Coverage')
            axes[0, 0].set_ylabel('Empirical Coverage')
            axes[0, 0].set_title(f'Calibration Curve (Error: {calib["calibration_error"]:.3f})')
            axes[0, 0].legend()
            axes[0, 0].grid(True, alpha=0.3)

        # Plot 2: Error vs Uncertainty
        if 'error_uncertainty_correlation' in analysis:
            corr = analysis['error_uncertainty_correlation']
            if 'bin_errors' in corr and 'bin_uncertainties' in corr:
                axes[0, 1].plot(corr['bin_uncertainties'], corr['bin_errors'], 'o-')
                axes[0, 1].set_xlabel('Average Uncertainty (std)')
                axes[0, 1].set_ylabel('Average Error')
                axes[0, 1].set_title(f'Error vs Uncertainty (r={corr["pearson_r"]:.3f})')
                axes[0, 1].grid(True, alpha=0.3)

        # Plot 3: Sharpness-Reliability
        if 'sharpness_reliability' in analysis:
            sr = analysis['sharpness_reliability']
            axes[1, 0].bar(['Sharpness', 'Reliability', 'Combined'],
                          [sr['sharpness'], sr['reliability'], sr['sharpness_reliability_score']])
            axes[1, 0].set_ylabel('Score')
            axes[1, 0].set_title('Sharpness-Reliability Analysis')
            axes[1, 0].grid(True, alpha=0.3)

        # Plot 4: Prediction intervals
        if 'mean' in self.predictions and 'variance' in self.predictions:
            mean_np = self.predictions['mean'].cpu().numpy().flatten()
            std_np = np.sqrt(self.predictions['variance'].cpu().numpy().flatten())
            targets_np = self.targets.cpu().numpy().flatten()

            # Sort by mean for visualization
            sort_idx = np.argsort(mean_np)
            mean_sorted = mean_np[sort_idx]
            std_sorted = std_np[sort_idx]
            targets_sorted = targets_np[sort_idx]

            axes[1, 1].fill_between(range(len(mean_sorted)),
                                   mean_sorted - 1.96*std_sorted,
                                   mean_sorted + 1.96*std_sorted,
                                   alpha=0.3, label='95% Prediction Interval')
            axes[1, 1].plot(mean_sorted, label='Predicted Mean')
            axes[1, 1].scatter(range(len(targets_sorted)), targets_sorted,
                             alpha=0.5, s=10, label='True Values')
            axes[1, 1].set_xlabel('Sample Index (sorted)')
            axes[1, 1].set_ylabel('Value')
            axes[1, 1].set_title('Prediction Intervals')
            axes[1, 1].legend()
            axes[1, 1].grid(True, alpha=0.3)

        plt.tight_layout()

        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"Uncertainty analysis plot saved to {save_path}")

        plt.show()


# Test the evaluation modules
if __name__ == "__main__":
    print("Testing Evaluation Modules...")

    # Test PerformanceMetrics
    print("\n1. Testing PerformanceMetrics:")
    metrics = PerformanceMetrics()

    # Generate test data
    batch_size = 100
    predictions = torch.randn(batch_size, 1)
    targets = predictions + 0.1 * torch.randn(batch_size, 1)
    predictions_std = 0.1 * torch.ones(batch_size, 1)

    # Test regression metrics
    reg_metrics = metrics.compute_regression_metrics(predictions, targets)
    print("Regression metrics:")
    for key, value in reg_metrics.items():
        print(f"  {key}: {value:.4f}")

    # Test uncertainty metrics
    unc_metrics = metrics.compute_uncertainty_metrics(predictions, predictions_std, targets)
    print("\nUncertainty metrics:")
    for key, value in unc_metrics.items():
        print(f"  {key}: {value:.4f}")

    # Test calibration metrics
    predicted_probs = torch.sigmoid(torch.randn(batch_size, 1))
    true_labels = torch.randint(0, 2, (batch_size, 1)).float()
    calib_metrics = metrics.compute_calibration_metrics(predicted_probs, true_labels)
    print("\nCalibration metrics:")
    for key, value in calib_metrics.items():
        if key != 'reliability_diagram':
            print(f"  {key}: {value:.4f}")

    # Test AblationStudy (simplified)
    print("\n2. Testing AblationStudy (conceptual):")
    print("Ablation study framework ready for use with actual models and data.")

    # Test CrossDatasetEvaluation (simplified)
    print("\n3. Testing CrossDatasetEvaluation (conceptual):")
    print("Cross-dataset evaluation framework ready for use with multiple datasets.")

    # Test UncertaintyAnalysis
    print("\n4. Testing UncertaintyAnalysis:")
    uncertainty_data = {
        'mean': predictions,
        'variance': predictions_std**2
    }
    uncertainty_analyzer = UncertaintyAnalysis(uncertainty_data, targets)
    analysis_results = uncertainty_analyzer.analyze_uncertainty()

    print("Uncertainty analysis completed:")
    for category, results in analysis_results.items():
        print(f"\n{category}:")
        if isinstance(results, dict):
            for key, value in results.items():
                if isinstance(value, (int, float)):
                    print(f"  {key}: {value:.4f}")
        else:
            print(f"  {results}")

    print("\nAll evaluation modules tested successfully!")
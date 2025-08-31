import numpy as np
import os
import torch
from torch.utils.data import Dataset, DataLoader
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
from typing import Tuple, List, Optional
import matplotlib.pyplot as plt

class PoissonDataGenerator:
    """Generate training data using the Poisson solver."""
    
    def __init__(self, n_points: int = 1000, seed: int = 42):
        """
        Initialize data generator.
        
        Args:
            n_points: Number of grid points
            seed: Random seed for reproducibility
        """
        self.n_points = n_points
        self.grid_points = np.linspace(0, 1, n_points)
        self.dx = self.grid_points[1] - self.grid_points[0]
        self.rng = np.random.RandomState(seed)
        
        # Create Laplacian matrix once
        self.A = self._create_laplacian_matrix()
    
    def _create_laplacian_matrix(self):
        """Create the discrete Laplacian matrix with Dirichlet BC."""
        n = self.n_points
        dx = self.dx
        
        # Standard discrete Laplacian
        main_diag = -2 * np.ones(n) / (dx**2)
        off_diag = np.ones(n - 1) / (dx**2)
        
        # Build matrix
        A = sp.diags([main_diag, off_diag, off_diag], [0, 1, -1], 
                     shape=(n, n), format='lil')
        
        # Apply Dirichlet BC
        A[0, :] = 0
        A[0, 0] = 1
        A[-1, :] = 0
        A[-1, -1] = 1
        
        return A.tocsr()
    
    def generate_sine_source(self, k: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Generate sine source with analytical solution."""
        if k is None:
            k = self.rng.randint(1, 10)
        
        x = np.sin(k * np.pi * self.grid_points)
        x[0] = 0.0
        x[-1] = 0.0
        
        # Solve Poisson equation
        u = spsolve(self.A, x)
        
        return x, u
    
    def generate_cosine_source(self, k: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Generate cosine source."""
        if k is None:
            k = self.rng.randint(1, 10)
        
        x = np.cos(k * np.pi * self.grid_points)
        x[0] = 0.0
        x[-1] = 0.0
        
        u = spsolve(self.A, x)
        
        return x, u
    
    def generate_sine_superposition(self, n_terms: Optional[int] = None, max_k: int = 10) -> Tuple[np.ndarray, np.ndarray]:
        """Generate a superposition of sine waves with random amplitudes and phases."""
        if n_terms is None:
            n_terms = int(self.rng.randint(2, 6))
        
        x = np.zeros(self.n_points)
        for _ in range(n_terms):
            k = int(self.rng.randint(1, max_k + 1))
            amplitude = self.rng.randn() / k  # decay with frequency
            phase = self.rng.rand() * 2 * np.pi
            x += amplitude * np.sin(k * np.pi * self.grid_points + phase)
        x[0] = 0.0
        x[-1] = 0.0
        
        u = spsolve(self.A, x)
        return x, u
    
    # Removed: generate_polynomial_source, generate_gaussian_mixture, generate_random_fourier

    def save_random_samples(self, num_samples: int = 100, out_dir: str = 'eval_plots') -> None:
        """Generate and save random sample plots of source x and solution u.
        Each sample randomly chooses a source type.
        """
        os.makedirs(out_dir, exist_ok=True)
        source_types = ['sine', 'cosine', 'sine_superposition']
        for i in range(num_samples):
            source_type = self.rng.choice(source_types)
            if source_type == 'sine':
                x, u = self.generate_sine_source()
                title = 'Sine'
            elif source_type == 'cosine':
                x, u = self.generate_cosine_source()
                title = 'Cosine'
            else:
                x, u = self.generate_sine_superposition()
                title = 'Sine Superposition'

            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            axes[0].plot(self.grid_points, x, 'b-', linewidth=2)
            axes[0].set_xlabel('Position')
            axes[0].set_ylabel('Source x')
            axes[0].set_title(f'{title} - Source')
            axes[0].grid(True, alpha=0.3)

            axes[1].plot(self.grid_points, u, 'r-', linewidth=2)
            axes[1].set_xlabel('Position')
            axes[1].set_ylabel('Solution u')
            axes[1].set_title('Poisson Solution u')
            axes[1].grid(True, alpha=0.3)

            plt.tight_layout()
            filename = os.path.join(out_dir, f"random_sample_{i:03d}.png")
            plt.savefig(filename, dpi=150, bbox_inches='tight')
            plt.close()
        print(f"Saved {num_samples} random samples to {out_dir}/random_sample_###.png")
    
    def generate_batch(self, batch_size: int = 32, source_types: Optional[List[str]] = None):
        """
        Generate a batch of training data.
        
        Args:
            batch_size: Number of samples
            source_types: List of source types to use
        
        Returns:
            x_batch: Source functions (batch_size, n_points)
            u_batch: Solution functions (batch_size, n_points)
        """
        if source_types is None:
            source_types = ['sine', 'cosine', 'sine_superposition']
        
        x_batch = []
        u_batch = []
        
        for _ in range(batch_size):
            source_type = self.rng.choice(source_types)
            
            if source_type == 'sine':
                x, u = self.generate_sine_source()
            elif source_type == 'cosine':
                x, u = self.generate_cosine_source()
            elif source_type == 'sine_superposition':
                x, u = self.generate_sine_superposition()
            else:
                raise ValueError(f"Unknown source type: {source_type}")
            
            x_batch.append(x)
            u_batch.append(u)
        
        return np.array(x_batch), np.array(u_batch)
    
    def visualize_samples(self, n_samples: int = 4):
        """Visualize some generated samples."""
        fig, axes = plt.subplots(n_samples, 2, figsize=(12, 3 * n_samples))
        
        source_types = ['sine', 'cosine', 'sine_superposition']
        
        for i in range(n_samples):
            if i < len(source_types):
                source_type = source_types[i]
            else:
                source_type = self.rng.choice(source_types)
            
            if source_type == 'sine':
                x, u = self.generate_sine_source()
                title = f'Sine'
            elif source_type == 'cosine':
                x, u = self.generate_cosine_source()
                title = f'Cosine'
            else:
                x, u = self.generate_sine_superposition()
                title = f'Sine Superposition'
            
            # Plot source
            axes[i, 0].plot(self.grid_points, x, 'b-', linewidth=2)
            axes[i, 0].set_xlabel('Position')
            axes[i, 0].set_ylabel('Source x')
            axes[i, 0].set_title(f'{title} - Source')
            axes[i, 0].grid(True, alpha=0.3)
            
            # Plot solution
            axes[i, 1].plot(self.grid_points, u, 'r-', linewidth=2)
            axes[i, 1].set_xlabel('Position')
            axes[i, 1].set_ylabel('Solution u')
            axes[i, 1].set_title(f'{title} - Solution')
            axes[i, 1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('training_data_samples.png', dpi=150, bbox_inches='tight')
        plt.close()
        print("Saved sample visualizations to training_data_samples.png")

class PoissonDataset(Dataset):
    """PyTorch Dataset for Poisson equation data."""
    
    def __init__(self, n_samples: int = 10000, n_points: int = 1000, 
                 source_types: Optional[List[str]] = None, seed: int = 42):
        """
        Initialize dataset.
        
        Args:
            n_samples: Number of samples to generate
            n_points: Number of grid points
            source_types: Types of sources to include
            seed: Random seed
        """
        self.generator = PoissonDataGenerator(n_points, seed)
        
        # Generate all data upfront for faster training
        print(f"Generating {n_samples} samples...")
        self.x_data, self.u_data = self.generator.generate_batch(n_samples, source_types)
        
        # Convert to torch tensors
        self.x_data = torch.FloatTensor(self.x_data)
        self.u_data = torch.FloatTensor(self.u_data)
        
        print(f"Dataset created with {len(self)} samples")
    
    def __len__(self):
        return len(self.x_data)
    
    def __getitem__(self, idx):
        return self.x_data[idx], self.u_data[idx]
    
    def get_stats(self):
        """Get dataset statistics."""
        stats = {
            'n_samples': len(self),
            'n_points': self.x_data.shape[1],
            'x_mean': self.x_data.mean().item(),
            'x_std': self.x_data.std().item(),
            'u_mean': self.u_data.mean().item(),
            'u_std': self.u_data.std().item(),
            'x_min': self.x_data.min().item(),
            'x_max': self.x_data.max().item(),
            'u_min': self.u_data.min().item(),
            'u_max': self.u_data.max().item()
        }
        return stats

def create_data_loaders(train_size: int = 8000, val_size: int = 1000, 
                        test_size: int = 1000, batch_size: int = 32,
                        n_points: int = 1000, num_workers: int = 0,
                        source_types: Optional[List[str]] = None):
    """
    Create train, validation, and test data loaders.
    
    Returns:
        train_loader, val_loader, test_loader
    """
    # Create datasets
    train_dataset = PoissonDataset(train_size, n_points, source_types=source_types, seed=42)
    val_dataset = PoissonDataset(val_size, n_points, source_types=source_types, seed=43)
    test_dataset = PoissonDataset(test_size, n_points, source_types=source_types, seed=44)
    
    # Create loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, 
                            shuffle=True, num_workers=num_workers)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, 
                          shuffle=False, num_workers=num_workers)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, 
                           shuffle=False, num_workers=num_workers)
    
    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    # Test the data generator
    print("Testing Poisson Data Generator")
    print("="*50)
    
    # Create generator
    generator = PoissonDataGenerator(n_points=1000)
    
    # Generate and visualize samples
    generator.visualize_samples(n_samples=5)

    # Generate 100 random samples and save plots
    generator.save_random_samples(num_samples=100, out_dir='eval_plots')
    
    # Generate a batch
    x_batch, u_batch = generator.generate_batch(batch_size=32)
    print(f"\nBatch shapes:")
    print(f"  x_batch: {x_batch.shape}")
    print(f"  u_batch: {u_batch.shape}")
    
    # Test PyTorch dataset
    print("\nTesting PyTorch Dataset")
    print("-"*50)
    
    dataset = PoissonDataset(n_samples=100, n_points=1000)
    stats = dataset.get_stats()
    
    print("Dataset statistics:")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.6f}")
        else:
            print(f"  {key}: {value}")
    
    # Test data loaders
    print("\nTesting Data Loaders")
    print("-"*50)
    
    train_loader, val_loader, test_loader = create_data_loaders(
        train_size=100, val_size=20, test_size=20, batch_size=16
    )
    
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")
    print(f"Test batches: {len(test_loader)}")
    
    # Sample one batch
    x_sample, u_sample = next(iter(train_loader))
    print(f"\nSample batch from train loader:")
    print(f"  x shape: {x_sample.shape}")
    print(f"  u shape: {u_sample.shape}")
    print(f"  x dtype: {x_sample.dtype}")
    print(f"  u dtype: {u_sample.dtype}")
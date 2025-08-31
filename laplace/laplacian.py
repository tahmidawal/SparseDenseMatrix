import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
from matplotlib import cm

def create_2d_laplacian(n):
    """
    Create a sparse 2D Laplacian matrix for an n x n grid.
    The Laplacian is discretized using finite differences.
    """
    N = n * n
    
    main_diag = -4 * np.ones(N)
    
    upper_diag = np.ones(N - 1)
    upper_diag[n-1::n] = 0
    
    lower_diag = np.ones(N - 1)
    lower_diag[n-1::n] = 0
    
    far_upper_diag = np.ones(N - n)
    far_lower_diag = np.ones(N - n)
    
    diagonals = [main_diag, upper_diag, lower_diag, far_upper_diag, far_lower_diag]
    offsets = [0, 1, -1, n, -n]
    
    A = sp.diags(diagonals, offsets, shape=(N, N), format='csr')
    
    return A

def generate_random_source(n, seed=None):
    """
    Generate a random source vector x for an n x n grid.
    """
    if seed is not None:
        np.random.seed(seed)
    
    x = np.random.randn(n * n)
    
    x = x / np.linalg.norm(x)
    
    return x

def solve_laplacian_system(n, source_type='random', seed=42):
    """
    Solve the system u = Ax where:
    - A is the sparse Laplacian matrix
    - x is the source vector (randomly generated)
    - u is the solution
    """
    print(f"Setting up {n}x{n} grid system...")
    
    A = create_2d_laplacian(n)
    print(f"Laplacian matrix shape: {A.shape}")
    print(f"Number of non-zero elements: {A.nnz}")
    print(f"Sparsity: {A.nnz / (n*n)**2:.4%}")
    
    if source_type == 'random':
        x = generate_random_source(n, seed)
    elif source_type == 'gaussian':
        x = np.zeros(n * n)
        center = n // 2
        idx = center * n + center
        x[idx] = 1.0
        
        sigma = n / 6
        for i in range(n):
            for j in range(n):
                dist_sq = (i - center)**2 + (j - center)**2
                x[i * n + j] = np.exp(-dist_sq / (2 * sigma**2))
    else:
        x = generate_random_source(n, seed)
    
    print("\nComputing u = Ax...")
    u = A.dot(x)
    
    X_grid = x.reshape(n, n)
    U_grid = u.reshape(n, n)
    
    return A, x, u, X_grid, U_grid

def visualize_results(X_grid, U_grid, n, plot_name='laplacian'):
    """
    Visualize the source vector x and solution u side by side.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    im1 = axes[0].imshow(X_grid, cmap='RdBu_r', interpolation='nearest')
    axes[0].set_title('Source Vector x (Random)', fontsize=14)
    axes[0].set_xlabel('Grid X')
    axes[0].set_ylabel('Grid Y')
    plt.colorbar(im1, ax=axes[0], fraction=0.046, pad=0.04)
    
    im2 = axes[1].imshow(U_grid, cmap='viridis', interpolation='nearest')
    axes[1].set_title('Solution u = Ax (Laplacian Applied)', fontsize=14)
    axes[1].set_xlabel('Grid X')
    axes[1].set_ylabel('Grid Y')
    plt.colorbar(im2, ax=axes[1], fraction=0.046, pad=0.04)
    
    plt.suptitle(f'Laplacian System: {n}x{n} Grid', fontsize=16)
    plt.tight_layout()
    
    # Save the figure
    filename = f'{plot_name}_{n}x{n}.png'
    plt.savefig(filename, dpi=150, bbox_inches='tight')
    print(f"Plot saved as: {filename}")
    plt.close()  # Close figure to free memory

def analyze_laplacian_properties(A, x, u):
    """
    Analyze properties of the Laplacian system.
    """
    print("\n" + "="*50)
    print("System Analysis:")
    print("="*50)
    
    print(f"Source vector stats:")
    print(f"  - Mean: {np.mean(x):.6f}")
    print(f"  - Std:  {np.std(x):.6f}")
    print(f"  - Min:  {np.min(x):.6f}")
    print(f"  - Max:  {np.max(x):.6f}")
    
    print(f"\nSolution vector stats:")
    print(f"  - Mean: {np.mean(u):.6f}")
    print(f"  - Std:  {np.std(u):.6f}")
    print(f"  - Min:  {np.min(u):.6f}")
    print(f"  - Max:  {np.max(u):.6f}")
    
    print(f"\nEnergy measures:")
    print(f"  - ||x||� = {np.linalg.norm(x):.6f}")
    print(f"  - ||u||� = {np.linalg.norm(u):.6f}")
    print(f"  - <x, u> = {np.dot(x, u):.6f}")

def main():
    """
    Main function to demonstrate the Laplacian solver system.
    """
    n = 50
    
    print("Laplacian Solver with Random Source Vector")
    print("="*50)
    print(f"Grid size: {n} x {n}")
    print(f"Total unknowns: {n*n}")
    print()
    
    A, x, u, X_grid, U_grid = solve_laplacian_system(n, source_type='random', seed=42)
    
    analyze_laplacian_properties(A, x, u)
    
    visualize_results(X_grid, U_grid, n, plot_name='laplacian_random')
    
    print("\nDemonstration with Gaussian source:")
    A_g, x_g, u_g, X_grid_g, U_grid_g = solve_laplacian_system(n, source_type='gaussian')
    visualize_results(X_grid_g, U_grid_g, n, plot_name='laplacian_gaussian')

if __name__ == "__main__":
    main()
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod

class AnalyticalFunction(ABC):
    """Abstract base class for analytical test functions with known Laplacian solutions."""
    
    @abstractmethod
    def evaluate(self, x):
        """Evaluate the function at points x."""
        pass
    
    @abstractmethod
    def laplacian(self, x):
        """Evaluate the analytical Laplacian at points x."""
        pass
    
    @abstractmethod
    def name(self):
        """Return the name of the function."""
        pass

class SineFunction(AnalyticalFunction):
    """Sine function with known Laplacian."""
    
    def __init__(self, k=1):
        """
        Initialize sine function: f(x) = sin(k*pi*x)
        Laplacian: f''(x) = -k^2*pi^2*sin(k*pi*x)
        """
        self.k = k
    
    def evaluate(self, x):
        return np.sin(self.k * np.pi * x)
    
    def laplacian(self, x):
        return -self.k**2 * np.pi**2 * np.sin(self.k * np.pi * x)
    
    def name(self):
        return f"sin({self.k}πx)"

class CosineFunction(AnalyticalFunction):
    """Cosine function with known Laplacian."""
    
    def __init__(self, k=1):
        """
        Initialize cosine function: f(x) = cos(k*pi*x)
        Laplacian: f''(x) = -k^2*pi^2*cos(k*pi*x)
        """
        self.k = k
    
    def evaluate(self, x):
        return np.cos(self.k * np.pi * x)
    
    def laplacian(self, x):
        return -self.k**2 * np.pi**2 * np.cos(self.k * np.pi * x)
    
    def name(self):
        return f"cos({self.k}πx)"

class PolynomialFunction(AnalyticalFunction):
    """Polynomial function with known Laplacian."""
    
    def __init__(self, degree=4):
        """
        Initialize polynomial function: f(x) = x^degree
        Laplacian: f''(x) = degree*(degree-1)*x^(degree-2)
        """
        self.degree = degree
    
    def evaluate(self, x):
        return x**self.degree
    
    def laplacian(self, x):
        if self.degree >= 2:
            return self.degree * (self.degree - 1) * x**(self.degree - 2)
        else:
            return np.zeros_like(x)
    
    def name(self):
        return f"x^{self.degree}"

class GaussianFunction(AnalyticalFunction):
    """Gaussian function with known Laplacian."""
    
    def __init__(self, sigma=0.1, mu=0.5):
        """
        Initialize Gaussian function: f(x) = exp(-(x-mu)^2/(2*sigma^2))
        Laplacian: f''(x) = ((x-mu)^2/sigma^4 - 1/sigma^2) * f(x)
        """
        self.sigma = sigma
        self.mu = mu
    
    def evaluate(self, x):
        return np.exp(-(x - self.mu)**2 / (2 * self.sigma**2))
    
    def laplacian(self, x):
        f = self.evaluate(x)
        return ((x - self.mu)**2 / self.sigma**4 - 1 / self.sigma**2) * f
    
    def name(self):
        return f"Gaussian(μ={self.mu}, σ={self.sigma})"

def create_1d_laplacian(n, dx=None, bc='dirichlet'):
    """
    Create a sparse 1D Laplacian matrix using finite differences.
    
    Parameters:
    -----------
    n : int
        Number of grid points
    dx : float
        Grid spacing (if None, assumes unit interval [0,1])
    bc : str
        Boundary condition type: 'dirichlet' or 'neumann'
    
    Returns:
    --------
    A : sparse matrix
        The 1D Laplacian operator matrix
    """
    if dx is None:
        dx = 1.0 / (n - 1)
    
    if bc == 'dirichlet':
        # For Dirichlet BC, we only compute Laplacian for interior points
        # Create matrix for interior points only
        n_interior = n - 2
        if n_interior <= 0:
            raise ValueError("Need at least 3 points for Dirichlet BC")
        
        # Create the full matrix including boundary handling
        A = sp.lil_matrix((n, n))
        
        # Set up the Laplacian for interior points
        for i in range(1, n-1):
            A[i, i-1] = 1.0 / (dx**2)
            A[i, i] = -2.0 / (dx**2)
            A[i, i+1] = 1.0 / (dx**2)
        
        # Boundary rows: u[0] = 0, u[n-1] = 0 (or pass through)
        A[0, 0] = 1.0  # First row: u[0] = boundary value
        A[n-1, n-1] = 1.0  # Last row: u[n-1] = boundary value
        
        A = A.tocsr()
    
    elif bc == 'neumann':
        # Neumann BC: derivative at boundary = 0
        main_diag = -2 * np.ones(n) / (dx**2)
        off_diag = np.ones(n - 1) / (dx**2)
        
        # Modify for Neumann BC at boundaries
        main_diag[0] = -1 / (dx**2)
        main_diag[-1] = -1 / (dx**2)
        
        diagonals = [main_diag, off_diag, off_diag]
        offsets = [0, 1, -1]
        
        A = sp.diags(diagonals, offsets, shape=(n, n), format='csr')
    
    else:
        # Standard case without special BC handling
        main_diag = -2 * np.ones(n) / (dx**2)
        off_diag = np.ones(n - 1) / (dx**2)
        
        diagonals = [main_diag, off_diag, off_diag]
        offsets = [0, 1, -1]
        
        A = sp.diags(diagonals, offsets, shape=(n, n), format='csr')
    
    return A

def solve_1d_laplacian_system(n, source_function, bc='dirichlet'):
    """
    Solve the 1D system u = Ax where:
    - A is the sparse 1D Laplacian matrix
    - x is the source vector
    - u is the solution (Laplacian of x)
    
    Parameters:
    -----------
    n : int
        Number of grid points
    source_function : AnalyticalFunction or str
        Either an AnalyticalFunction object or 'random' for random source
    bc : str
        Boundary condition type
    
    Returns:
    --------
    grid_points : array
        The x-coordinates of the grid
    x : array
        The source vector
    u_numerical : array
        The numerical solution (Ax)
    u_analytical : array or None
        The analytical solution if available
    A : sparse matrix
        The Laplacian operator
    """
    grid_points = np.linspace(0, 1, n)
    dx = grid_points[1] - grid_points[0]
    
    A = create_1d_laplacian(n, dx, bc)
    
    if isinstance(source_function, AnalyticalFunction):
        x = source_function.evaluate(grid_points)
        u_analytical = source_function.laplacian(grid_points)
        
        if bc == 'dirichlet':
            # For Dirichlet BC, set boundary values to zero for the Laplacian
            u_analytical[0] = 0
            u_analytical[-1] = 0
    elif source_function == 'random':
        np.random.seed(42)
        # Create a smooth Gaussian random function
        # Generate random Gaussian centers
        n_gaussians = 5  # Number of Gaussian bumps
        centers = np.random.rand(n_gaussians)
        amplitudes = np.random.randn(n_gaussians)
        widths = 0.05 + 0.1 * np.random.rand(n_gaussians)  # Random widths between 0.05 and 0.15
        
        # Build the random Gaussian mixture
        x = np.zeros(n)
        for i in range(n_gaussians):
            x += amplitudes[i] * np.exp(-(grid_points - centers[i])**2 / (2 * widths[i]**2))
        
        x = x / np.linalg.norm(x)  # Normalize
        u_analytical = None
    else:
        raise ValueError("source_function must be AnalyticalFunction or 'random'")
    
    u_numerical = A.dot(x)
    
    return grid_points, x, u_numerical, u_analytical, A

def analyze_error(u_numerical, u_analytical):
    """
    Compute various error metrics between numerical and analytical solutions.
    
    Returns:
    --------
    dict : Dictionary containing error metrics
    """
    if u_analytical is None:
        return None
    
    error = u_numerical - u_analytical
    
    metrics = {
        'l2_error': np.linalg.norm(error),
        'l2_relative': np.linalg.norm(error) / np.linalg.norm(u_analytical),
        'max_error': np.max(np.abs(error)),
        'mean_error': np.mean(error),
        'rmse': np.sqrt(np.mean(error**2))
    }
    
    return metrics

def visualize_1d_results(grid_points, x, u_numerical, u_analytical=None, 
                        func_name="Unknown", save_plot=True):
    """
    Visualize the 1D source function and its Laplacian.
    """
    if u_analytical is not None:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        axes[0, 0].plot(grid_points, x, 'b-', linewidth=2, label='Source x')
        axes[0, 0].set_xlabel('Position')
        axes[0, 0].set_ylabel('Value')
        axes[0, 0].set_title(f'Source Function: {func_name}')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].legend()
        
        axes[0, 1].plot(grid_points, u_numerical, 'r-', linewidth=2, label='Numerical u = Ax')
        axes[0, 1].plot(grid_points, u_analytical, 'g--', linewidth=2, label='Analytical u')
        axes[0, 1].set_xlabel('Position')
        axes[0, 1].set_ylabel('Laplacian Value')
        axes[0, 1].set_title('Laplacian: Numerical vs Analytical')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].legend()
        
        error = u_numerical - u_analytical
        axes[1, 0].plot(grid_points, error, 'k-', linewidth=2)
        axes[1, 0].set_xlabel('Position')
        axes[1, 0].set_ylabel('Error')
        axes[1, 0].set_title('Numerical Error (u_numerical - u_analytical)')
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
        
        metrics = analyze_error(u_numerical, u_analytical)
        if metrics:
            text_str = '\n'.join([
                f"L2 Error: {metrics['l2_error']:.2e}",
                f"L2 Relative: {metrics['l2_relative']:.2e}",
                f"Max Error: {metrics['max_error']:.2e}",
                f"RMSE: {metrics['rmse']:.2e}"
            ])
            axes[1, 1].text(0.1, 0.5, text_str, transform=axes[1, 1].transAxes,
                           fontsize=12, verticalalignment='center',
                           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
            axes[1, 1].set_title('Error Metrics')
            axes[1, 1].axis('off')
        
        plt.suptitle(f'1D Laplacian Analysis: {func_name}', fontsize=16)
    else:
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        axes[0].plot(grid_points, x, 'b-', linewidth=2)
        axes[0].set_xlabel('Position')
        axes[0].set_ylabel('Value')
        axes[0].set_title('Source Function x (Gaussian Random Mixture)')
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(grid_points, u_numerical, 'r-', linewidth=2)
        axes[1].set_xlabel('Position')
        axes[1].set_ylabel('Laplacian Value')
        axes[1].set_title('Solution u = Ax')
        axes[1].grid(True, alpha=0.3)
        
        plt.suptitle('1D Laplacian System: Gaussian Random Mixture', fontsize=16)
    
    plt.tight_layout()
    
    if save_plot:
        filename = f'laplacian_1d_{func_name.replace(" ", "_").replace("(", "").replace(")", "")}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Plot saved as: {filename}")
    
    plt.close()

def convergence_analysis(test_function, n_values=[10, 20, 40, 80, 160]):
    """
    Perform convergence analysis with different grid resolutions.
    """
    errors = []
    
    for n in n_values:
        grid_points, x, u_numerical, u_analytical, A = solve_1d_laplacian_system(
            n, test_function, bc='dirichlet'
        )
        
        if u_analytical is not None:
            metrics = analyze_error(u_numerical, u_analytical)
            errors.append(metrics['l2_error'])
        else:
            break
    
    if errors:
        plt.figure(figsize=(10, 6))
        plt.loglog(n_values[:len(errors)], errors, 'bo-', linewidth=2, markersize=8)
        
        theoretical_slope = -2
        theoretical_line = errors[0] * (np.array(n_values[:len(errors)]) / n_values[0])**theoretical_slope
        plt.loglog(n_values[:len(errors)], theoretical_line, 'r--', 
                  linewidth=1, label=f'O(n^{theoretical_slope})')
        
        plt.xlabel('Number of Grid Points (n)')
        plt.ylabel('L2 Error')
        plt.title(f'Convergence Analysis: {test_function.name()}')
        plt.grid(True, which="both", ls="-", alpha=0.2)
        plt.legend()
        
        filename = f'convergence_{test_function.name().replace(" ", "_")}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Convergence plot saved as: {filename}")
        plt.close()

def main():
    """
    Main function demonstrating 1D Laplacian solver with analytical comparisons.
    """
    print("="*60)
    print("1D Laplacian Solver with Analytical Solutions")
    print("="*60)
    
    n = 1000
    
    test_functions = [
        SineFunction(k=2),
        CosineFunction(k=3),
        PolynomialFunction(degree=4),
        GaussianFunction(sigma=0.1, mu=0.5)
    ]
    
    print(f"\nUsing {n} grid points for demonstrations")
    print(f"Sparse matrix size: {n}x{n}")
    print(f"Total elements: {n*n:,}")
    print(f"Non-zero elements: ~{3*n-2:,} (tridiagonal)")
    print(f"Sparsity: {(3*n-2)/(n*n)*100:.4f}%\n")
    
    for func in test_functions:
        print(f"\nTesting: {func.name()}")
        print("-" * 40)
        
        grid_points, x, u_numerical, u_analytical, A = solve_1d_laplacian_system(
            n, func, bc='dirichlet'
        )
        
        metrics = analyze_error(u_numerical, u_analytical)
        if metrics:
            print(f"L2 Error: {metrics['l2_error']:.2e}")
            print(f"L2 Relative Error: {metrics['l2_relative']:.2e}")
            print(f"Max Error: {metrics['max_error']:.2e}")
            print(f"RMSE: {metrics['rmse']:.2e}")
        
        visualize_1d_results(grid_points, x, u_numerical, u_analytical, 
                           func.name(), save_plot=True)
    
    print("\n" + "="*60)
    print("Testing with Gaussian Random Mixture Source")
    print("="*60)
    
    grid_points, x, u_numerical, u_analytical, A = solve_1d_laplacian_system(
        n, 'random', bc='dirichlet'
    )
    
    print(f"Source norm: ||x|| = {np.linalg.norm(x):.6f}")
    print(f"Solution norm: ||u|| = {np.linalg.norm(u_numerical):.6f}")
    
    visualize_1d_results(grid_points, x, u_numerical, None, "random", save_plot=True)
    
    print("\n" + "="*60)
    print("Convergence Analysis")
    print("="*60)
    
    print("\nAnalyzing convergence for sine function...")
    convergence_analysis(SineFunction(k=2))
    
    print("\nAll plots have been saved to the current directory.")

if __name__ == "__main__":
    main()
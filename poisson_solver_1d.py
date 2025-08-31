import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt
from abc import ABC, abstractmethod

class PoissonSource(ABC):
    """Abstract base class for source functions with known Poisson solutions."""
    
    @abstractmethod
    def source(self, t):
        """The source term x in the Poisson equation ∇²u = x."""
        pass
    
    @abstractmethod
    def analytical_solution(self, t):
        """The analytical solution u to ∇²u = x with given BCs."""
        pass
    
    @abstractmethod
    def name(self):
        """Return the name of the source function."""
        pass

class ConstantSource(PoissonSource):
    """Constant source with parabolic solution."""
    
    def __init__(self, value=-2.0):
        """
        Source: x = value (constant)
        Solution: u = -value*t²/2 + C*t + D
        With BC u(0)=u(1)=0: u = -value*t*(1-t)/2
        """
        self.value = value
    
    def source(self, t):
        return self.value * np.ones_like(t)
    
    def analytical_solution(self, t):
        # With Dirichlet BC u(0)=u(1)=0
        return -self.value * t * (1 - t) / 2
    
    def name(self):
        return f"Constant({self.value})"

class SineSource(PoissonSource):
    """Sine source with sine solution."""
    
    def __init__(self, k=2):
        """
        Source: x = sin(kπt)
        Solution: u = -sin(kπt)/(k²π²)
        """
        self.k = k
    
    def source(self, t):
        return np.sin(self.k * np.pi * t)
    
    def analytical_solution(self, t):
        # The solution to ∇²u = sin(kπt) with u(0)=u(1)=0
        return -np.sin(self.k * np.pi * t) / (self.k**2 * np.pi**2)
    
    def name(self):
        return f"sin({self.k}πt)"

class PolynomialSource(PoissonSource):
    """Polynomial source with polynomial solution."""
    
    def __init__(self, degree=2):
        """
        Source: x = t^degree
        Solution: Integrate twice and apply BCs
        """
        self.degree = degree
    
    def source(self, t):
        return t**self.degree
    
    def analytical_solution(self, t):
        # For t^n: ∇²u = t^n → d²u/dt² = t^n
        # Integrating twice: u = t^(n+2)/((n+2)(n+1)) + At + B
        # With BC u(0)=0: B=0
        # With BC u(1)=0: 1/((n+2)(n+1)) + A = 0
        # So A = -1/((n+2)(n+1))
        # Final solution: u = t^(n+2)/((n+2)(n+1)) - t/((n+2)(n+1))
        
        n = self.degree
        coeff = 1.0 / ((n + 2) * (n + 1))
        return coeff * (t**(n + 2) - t)
    
    def name(self):
        return f"t^{self.degree}"

class GaussianSource(PoissonSource):
    """Gaussian source (no simple analytical solution)."""
    
    def __init__(self, sigma=0.1, mu=0.5):
        self.sigma = sigma
        self.mu = mu
    
    def source(self, t):
        return np.exp(-(t - self.mu)**2 / (2 * self.sigma**2))
    
    def analytical_solution(self, t):
        # No simple closed form - return None
        return None
    
    def name(self):
        return f"Gaussian(μ={self.mu}, σ={self.sigma})"

def create_poisson_matrix(n, dx=None, bc='dirichlet'):
    """
    Create the Laplacian matrix for solving the Poisson equation.
    This is the same as the Laplacian matrix but properly conditioned for solving.
    """
    if dx is None:
        dx = 1.0 / (n - 1)
    
    # Create the standard discrete Laplacian
    main_diag = -2 * np.ones(n) / (dx**2)
    off_diag = np.ones(n - 1) / (dx**2)
    
    # Build the matrix
    A = sp.diags([main_diag, off_diag, off_diag], [0, 1, -1], shape=(n, n), format='lil')
    
    if bc == 'dirichlet':
        # For Dirichlet BC, modify first and last rows
        # First row: u[0] = 0
        A[0, :] = 0
        A[0, 0] = 1
        
        # Last row: u[n-1] = 0
        A[-1, :] = 0
        A[-1, -1] = 1
    
    return A.tocsr()

def solve_poisson_1d(n, source_function, bc='dirichlet'):
    """
    Solve the 1D Poisson equation: ∇²u = x
    
    This is the INVERSE problem:
    - Given: x (source term)
    - Solve for: u such that Au = x
    
    Parameters:
    -----------
    n : int
        Number of grid points
    source_function : PoissonSource or str
        Source function or 'random' for Gaussian mixture
    bc : str
        Boundary condition type ('dirichlet' or 'neumann')
    
    Returns:
    --------
    grid_points : array
        The spatial coordinates
    x : array
        The source term (given)
    u_numerical : array
        The numerical solution (solved)
    u_analytical : array or None
        The analytical solution if available
    A : sparse matrix
        The Laplacian operator matrix
    """
    grid_points = np.linspace(0, 1, n)
    dx = grid_points[1] - grid_points[0]
    
    # Create the Poisson matrix
    A = create_poisson_matrix(n, dx, bc)
    
    # Generate source term
    if isinstance(source_function, PoissonSource):
        x = source_function.source(grid_points)
        u_analytical = source_function.analytical_solution(grid_points)
        
        if bc == 'dirichlet':
            # Set source to 0 at boundaries for consistency
            x[0] = 0
            x[-1] = 0
            if u_analytical is not None:
                u_analytical[0] = 0
                u_analytical[-1] = 0
    
    elif source_function == 'random':
        np.random.seed(42)
        # Create smooth Gaussian mixture source
        n_gaussians = 3
        x = np.zeros(n)
        for i in range(n_gaussians):
            center = np.random.rand()
            amplitude = np.random.randn()
            width = 0.05 + 0.05 * np.random.rand()
            x += amplitude * np.exp(-(grid_points - center)**2 / (2 * width**2))
        
        # Set boundaries to 0 for Dirichlet BC
        if bc == 'dirichlet':
            x[0] = 0
            x[-1] = 0
        
        u_analytical = None
    else:
        raise ValueError("source_function must be PoissonSource or 'random'")
    
    # SOLVE THE POISSON EQUATION: Au = x
    u_numerical = spsolve(A, x)
    
    # Verify the solution by computing Au
    residual = A.dot(u_numerical) - x
    max_residual = np.max(np.abs(residual))
    
    return grid_points, x, u_numerical, u_analytical, A, max_residual

def analyze_solution(x, u_numerical, u_analytical, max_residual):
    """Analyze the Poisson solution quality."""
    metrics = {
        'max_residual': max_residual,
        'source_norm': np.linalg.norm(x),
        'solution_norm': np.linalg.norm(u_numerical),
        'source_mean': np.mean(x),
        'solution_mean': np.mean(u_numerical)
    }
    
    if u_analytical is not None:
        error = u_numerical - u_analytical
        metrics.update({
            'l2_error': np.linalg.norm(error),
            'l2_relative': np.linalg.norm(error) / (np.linalg.norm(u_analytical) + 1e-10),
            'max_error': np.max(np.abs(error)),
            'rmse': np.sqrt(np.mean(error**2))
        })
    
    return metrics

def visualize_poisson_solution(grid_points, x, u_numerical, u_analytical=None, 
                              func_name="Unknown", max_residual=0, save_plot=True):
    """Visualize the Poisson equation solution."""
    
    if u_analytical is not None:
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        
        # Plot 1: Source term x
        axes[0, 0].plot(grid_points, x, 'b-', linewidth=2)
        axes[0, 0].set_xlabel('Position t')
        axes[0, 0].set_ylabel('Source x(t)')
        axes[0, 0].set_title(f'Source Term: {func_name}', fontsize=12, weight='bold')
        axes[0, 0].grid(True, alpha=0.3)
        axes[0, 0].axhline(y=0, color='k', linestyle='-', alpha=0.2)
        
        # Plot 2: Solution u
        axes[0, 1].plot(grid_points, u_numerical, 'r-', linewidth=2, label='Numerical u')
        axes[0, 1].plot(grid_points, u_analytical, 'g--', linewidth=2, label='Analytical u')
        axes[0, 1].set_xlabel('Position t')
        axes[0, 1].set_ylabel('Solution u(t)')
        axes[0, 1].set_title('Solution to ∇²u = x', fontsize=12, weight='bold')
        axes[0, 1].grid(True, alpha=0.3)
        axes[0, 1].axhline(y=0, color='k', linestyle='-', alpha=0.2)
        axes[0, 1].legend()
        
        # Plot 3: Error
        error = u_numerical - u_analytical
        axes[1, 0].plot(grid_points, error, 'k-', linewidth=2)
        axes[1, 0].set_xlabel('Position t')
        axes[1, 0].set_ylabel('Error')
        axes[1, 0].set_title('Numerical Error (u_num - u_analytical)', fontsize=12)
        axes[1, 0].grid(True, alpha=0.3)
        axes[1, 0].axhline(y=0, color='r', linestyle='--', alpha=0.5)
        
        # Plot 4: Metrics
        metrics = analyze_solution(x, u_numerical, u_analytical, max_residual)
        text_str = f"Residual ||Au-x||∞: {max_residual:.2e}\n"
        text_str += f"L2 Error: {metrics['l2_error']:.2e}\n"
        text_str += f"Max Error: {metrics['max_error']:.2e}\n"
        text_str += f"RMSE: {metrics['rmse']:.2e}"
        
        axes[1, 1].text(0.1, 0.5, text_str, transform=axes[1, 1].transAxes,
                       fontsize=12, verticalalignment='center',
                       bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
        axes[1, 1].set_title('Solution Quality', fontsize=12)
        axes[1, 1].axis('off')
    
    else:
        # No analytical solution - simpler plot
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Plot 1: Source term
        axes[0].plot(grid_points, x, 'b-', linewidth=2)
        axes[0].set_xlabel('Position t')
        axes[0].set_ylabel('Source x(t)')
        axes[0].set_title(f'Source Term (Given)', fontsize=12, weight='bold')
        axes[0].grid(True, alpha=0.3)
        
        # Plot 2: Solution
        axes[1].plot(grid_points, u_numerical, 'r-', linewidth=2)
        axes[1].set_xlabel('Position t')
        axes[1].set_ylabel('Solution u(t)')
        axes[1].set_title('Solution to ∇²u = x', fontsize=12, weight='bold')
        axes[1].grid(True, alpha=0.3)
        
        # Plot 3: Verification - compute Laplacian of solution
        n = len(grid_points)
        dx = grid_points[1] - grid_points[0]
        laplacian_of_u = np.zeros_like(u_numerical)
        for i in range(1, n-1):
            laplacian_of_u[i] = (u_numerical[i-1] - 2*u_numerical[i] + u_numerical[i+1]) / (dx**2)
        
        axes[2].plot(grid_points, x, 'b-', linewidth=2, alpha=0.7, label='Original x')
        axes[2].plot(grid_points[1:-1], laplacian_of_u[1:-1], 'r--', linewidth=2, label='∇²u (computed)')
        axes[2].set_xlabel('Position t')
        axes[2].set_ylabel('Value')
        axes[2].set_title(f'Verification: ∇²u ≈ x (Residual: {max_residual:.2e})', fontsize=12)
        axes[2].grid(True, alpha=0.3)
        axes[2].legend()
    
    plt.suptitle(f'Poisson Equation Solution: {func_name}', fontsize=14, weight='bold')
    plt.tight_layout()
    
    if save_plot:
        filename = f'poisson_solution_{func_name.replace(" ", "_").replace("(", "").replace(")", "")}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Plot saved as: {filename}")
    
    plt.close()

def convergence_analysis(source_func, n_values=[20, 40, 80, 160, 320]):
    """Analyze convergence of the Poisson solver."""
    errors = []
    residuals = []
    
    for n in n_values:
        grid_points, x, u_numerical, u_analytical, A, max_residual = solve_poisson_1d(
            n, source_func, bc='dirichlet'
        )
        
        residuals.append(max_residual)
        
        if u_analytical is not None:
            metrics = analyze_solution(x, u_numerical, u_analytical, max_residual)
            errors.append(metrics['l2_error'])
    
    if errors:
        plt.figure(figsize=(12, 5))
        
        # Plot convergence
        plt.subplot(1, 2, 1)
        plt.loglog(n_values[:len(errors)], errors, 'bo-', linewidth=2, markersize=8)
        
        # Theoretical second-order convergence
        theoretical_slope = -2
        theoretical_line = errors[0] * (np.array(n_values[:len(errors)]) / n_values[0])**theoretical_slope
        plt.loglog(n_values[:len(errors)], theoretical_line, 'r--', 
                  linewidth=1, label=f'O(n^{theoretical_slope})')
        
        plt.xlabel('Number of Grid Points (n)')
        plt.ylabel('L2 Error')
        plt.title(f'Convergence: {source_func.name()}')
        plt.grid(True, which="both", ls="-", alpha=0.2)
        plt.legend()
        
        # Plot residuals
        plt.subplot(1, 2, 2)
        plt.loglog(n_values[:len(residuals)], residuals, 'go-', linewidth=2, markersize=8)
        plt.xlabel('Number of Grid Points (n)')
        plt.ylabel('Max Residual ||Au-x||∞')
        plt.title('Solver Residual')
        plt.grid(True, which="both", ls="-", alpha=0.2)
        
        plt.suptitle('Poisson Solver Convergence Analysis', fontsize=14, weight='bold')
        plt.tight_layout()
        
        filename = f'poisson_convergence_{source_func.name().replace(" ", "_")}.png'
        plt.savefig(filename, dpi=150, bbox_inches='tight')
        print(f"Convergence plot saved as: {filename}")
        plt.close()

def main():
    """Main function demonstrating the Poisson equation solver."""
    print("="*70)
    print("1D POISSON EQUATION SOLVER")
    print("="*70)
    print("\nSolving: ∇²u = x (INVERSE PROBLEM)")
    print("Given source x, find solution u")
    print("-"*70)
    
    n = 1000
    print(f"\nUsing {n} grid points")
    print(f"Sparse matrix size: {n}×{n}")
    print(f"Non-zero elements: ~{3*n-2:,} (tridiagonal)")
    print(f"Sparsity: {(3*n-2)/(n*n)*100:.4f}%\n")
    
    # Test with known analytical solutions
    test_sources = [
        ConstantSource(-2.0),
        SineSource(k=2),
        SineSource(k=4),
        PolynomialSource(degree=2),
        PolynomialSource(degree=3),
        GaussianSource(sigma=0.1, mu=0.5)
    ]
    
    print("\nTesting with analytical sources:")
    print("="*70)
    
    for source in test_sources:
        print(f"\nSource: {source.name()}")
        print("-" * 40)
        
        grid_points, x, u_numerical, u_analytical, A, max_residual = solve_poisson_1d(
            n, source, bc='dirichlet'
        )
        
        print(f"Max residual ||Au-x||∞: {max_residual:.2e}")
        
        if u_analytical is not None:
            metrics = analyze_solution(x, u_numerical, u_analytical, max_residual)
            print(f"L2 Error: {metrics['l2_error']:.2e}")
            print(f"Max Error: {metrics['max_error']:.2e}")
            print(f"RMSE: {metrics['rmse']:.2e}")
        else:
            print("(No analytical solution available)")
        
        visualize_poisson_solution(grid_points, x, u_numerical, u_analytical, 
                                 source.name(), max_residual, save_plot=True)
    
    print("\n" + "="*70)
    print("Testing with Random Gaussian Mixture Source")
    print("="*70)
    
    grid_points, x, u_numerical, u_analytical, A, max_residual = solve_poisson_1d(
        n, 'random', bc='dirichlet'
    )
    
    print(f"Source norm: ||x|| = {np.linalg.norm(x):.6f}")
    print(f"Solution norm: ||u|| = {np.linalg.norm(u_numerical):.6f}")
    print(f"Max residual ||Au-x||∞: {max_residual:.2e}")
    
    visualize_poisson_solution(grid_points, x, u_numerical, None, 
                             "Random_Gaussian_Mixture", max_residual, save_plot=True)
    
    print("\n" + "="*70)
    print("Convergence Analysis")
    print("="*70)
    
    print("\nAnalyzing convergence for sine source...")
    convergence_analysis(SineSource(k=2))
    
    print("\n" + "="*70)
    print("KEY DIFFERENCES FROM LAPLACIAN CODE:")
    print("="*70)
    print("• Laplacian (forward):  u = Ax  (compute derivative)")
    print("• Poisson (inverse):    Au = x  (solve for u)")
    print("• We're SOLVING a PDE, not just applying an operator")
    print("• Input x is the source/forcing term")
    print("• Output u is the solution to the differential equation")
    print("\nAll plots have been saved to the current directory.")

if __name__ == "__main__":
    main()
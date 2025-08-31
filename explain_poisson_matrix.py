import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve
import matplotlib.pyplot as plt

def explain_matrix_A_and_solution():
    """
    Detailed explanation of matrix A and how we solve Au = x
    """
    print("="*80)
    print("WHAT IS MATRIX A IN THE POISSON SOLVER?")
    print("="*80)
    
    print("\n1. THE PROBLEM WE'RE SOLVING:")
    print("-" * 50)
    print("   Poisson equation: ∇²u = x")
    print("   In discrete form: Au = x")
    print("   Where:")
    print("   - A is the discrete Laplacian matrix")
    print("   - x is the given source/forcing term (input)")
    print("   - u is the unknown solution we solve for (output)")
    
    print("\n2. HOW MATRIX A IS CONSTRUCTED:")
    print("-" * 50)
    
    # Small example for clarity
    n = 5
    dx = 1.0 / (n - 1)
    
    print(f"\n   Example with n={n} points, dx={dx:.3f}")
    print("\n   Step 1: Start with standard discrete Laplacian")
    print("   Each row implements: (u[i-1] - 2*u[i] + u[i+1]) / dx²")
    
    # Show the basic Laplacian structure
    print("\n   Basic Laplacian structure (before BC):")
    print("        ⎡ -2   1   0   0   0 ⎤")
    print("        ⎢  1  -2   1   0   0 ⎥")
    print("   A₀ = ⎢  0   1  -2   1   0 ⎥ × (1/dx²)")
    print("        ⎢  0   0   1  -2   1 ⎥")
    print("        ⎣  0   0   0   1  -2 ⎦")
    
    print("\n   Step 2: Apply Dirichlet boundary conditions")
    print("   We want u[0] = 0 and u[n-1] = 0")
    print("   So we modify first and last rows:")
    
    print("\n   Final matrix A (with Dirichlet BC):")
    print("        ⎡  1   0   0   0   0 ⎤  ← Forces u[0] = 0")
    print("        ⎢  1  -2   1   0   0 ⎥")
    print("   A =  ⎢  0   1  -2   1   0 ⎥ × (1/dx²)")
    print("        ⎢  0   0   1  -2   1 ⎥")
    print("        ⎣  0   0   0   0   1 ⎦  ← Forces u[4] = 0")
    
    print("\n   Note: First and last rows enforce boundary conditions!")
    
    print("\n3. HOW WE SOLVE Au = x:")
    print("-" * 50)
    print("\n   Given: x (source vector)")
    print("   Find: u such that Au = x")
    print("\n   Solution method: u = A⁻¹x (conceptually)")
    print("   Actual implementation: u = spsolve(A, x)")
    print("\n   spsolve uses efficient sparse matrix algorithms:")
    print("   - LU decomposition for general matrices")
    print("   - Optimized for tridiagonal structure")
    print("   - Much faster than computing A⁻¹ explicitly")
    
    # Create actual example
    print("\n4. CONCRETE NUMERICAL EXAMPLE:")
    print("-" * 50)
    
    n = 7
    dx = 1.0 / (n - 1)
    t = np.linspace(0, 1, n)
    
    # Create the matrix A
    main_diag = -2 * np.ones(n) / (dx**2)
    off_diag = np.ones(n - 1) / (dx**2)
    A = sp.diags([main_diag, off_diag, off_diag], [0, 1, -1], shape=(n, n), format='lil')
    
    # Apply Dirichlet BC
    A[0, :] = 0
    A[0, 0] = 1
    A[-1, :] = 0
    A[-1, -1] = 1
    A = A.tocsr()
    
    # Create a simple source
    x = np.ones(n) * 2  # Constant source = 2
    x[0] = 0  # BC
    x[-1] = 0  # BC
    
    # Solve
    u = spsolve(A, x)
    
    print(f"\n   Source x = {x}")
    print(f"   Solution u = {np.round(u, 4)}")
    
    # Verify: compute Au and compare with x
    Au = A.dot(u)
    print(f"\n   Verification: Au = {np.round(Au, 4)}")
    print(f"   Original x =     {x}")
    print(f"   Max error |Au - x| = {np.max(np.abs(Au - x)):.2e}")
    
    # Visualize
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Plot 1: Matrix structure
    ax = axes[0, 0]
    A_dense = A.toarray()
    im = ax.imshow(A_dense, cmap='RdBu_r', vmin=-np.max(np.abs(A_dense)), vmax=np.max(np.abs(A_dense)))
    ax.set_title('Matrix A Structure', fontsize=12, weight='bold')
    ax.set_xlabel('Column j')
    ax.set_ylabel('Row i')
    plt.colorbar(im, ax=ax, fraction=0.046)
    
    # Plot 2: Source and solution
    ax = axes[0, 1]
    ax.plot(t, x, 'bo-', label='Source x (given)', linewidth=2, markersize=8)
    ax.plot(t, u, 'rs-', label='Solution u (computed)', linewidth=2, markersize=8)
    ax.set_xlabel('Position t')
    ax.set_ylabel('Value')
    ax.set_title('Solving Au = x', fontsize=12, weight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Plot 3: Verification
    ax = axes[0, 2]
    ax.plot(t, x, 'bo-', label='Original x', linewidth=2, markersize=8)
    ax.plot(t, Au, 'g^--', label='Au (computed)', linewidth=2, markersize=6)
    ax.set_xlabel('Position t')
    ax.set_ylabel('Value')
    ax.set_title('Verification: Au ≈ x', fontsize=12, weight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Plot 4: Larger example with sine source
    ax = axes[1, 0]
    n_large = 50
    t_large = np.linspace(0, 1, n_large)
    dx_large = 1.0 / (n_large - 1)
    
    # Build larger A
    A_large = sp.diags([-2*np.ones(n_large)/(dx_large**2), 
                        np.ones(n_large-1)/(dx_large**2), 
                        np.ones(n_large-1)/(dx_large**2)],
                       [0, 1, -1], shape=(n_large, n_large), format='lil')
    A_large[0, :] = 0
    A_large[0, 0] = 1
    A_large[-1, :] = 0
    A_large[-1, -1] = 1
    A_large = A_large.tocsr()
    
    # Sine source
    x_sine = np.sin(2 * np.pi * t_large)
    x_sine[0] = 0
    x_sine[-1] = 0
    
    # Solve
    u_sine = spsolve(A_large, x_sine)
    
    ax.plot(t_large, x_sine, 'b-', label='x = sin(2πt)', linewidth=2)
    ax.plot(t_large, u_sine, 'r-', label='u (solution)', linewidth=2)
    ax.set_xlabel('Position t')
    ax.set_ylabel('Value')
    ax.set_title('Sine Source Example (n=50)', fontsize=12, weight='bold')
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    # Plot 5: Sparsity pattern
    ax = axes[1, 1]
    ax.spy(A_large, markersize=2)
    ax.set_title(f'Sparsity Pattern ({n_large}×{n_large})', fontsize=12, weight='bold')
    ax.set_xlabel('Column')
    ax.set_ylabel('Row')
    
    # Plot 6: Solution algorithm
    ax = axes[1, 2]
    ax.text(0.5, 0.9, 'Solution Algorithm', fontsize=14, ha='center', weight='bold',
            transform=ax.transAxes)
    
    algo_text = """
1. Form sparse matrix A (tridiagonal)
2. Set up source vector x
3. Apply boundary conditions
4. Call spsolve(A, x):
   • LU factorization: A = LU
   • Forward solve: Ly = x
   • Backward solve: Uu = y
5. Return solution u
    """
    ax.text(0.1, 0.05, algo_text, fontsize=11, transform=ax.transAxes,
            verticalalignment='bottom', family='monospace')
    ax.axis('off')
    
    plt.suptitle('Matrix A and Solution Process in Poisson Solver', fontsize=16, weight='bold')
    plt.tight_layout()
    plt.savefig('poisson_matrix_explanation.png', dpi=150, bbox_inches='tight')
    print("\nVisualization saved as: poisson_matrix_explanation.png")
    plt.close()

def show_step_by_step():
    """Show step-by-step solution process"""
    print("\n" + "="*80)
    print("STEP-BY-STEP SOLUTION PROCESS")
    print("="*80)
    
    n = 5
    dx = 1.0 / (n - 1)
    
    print(f"\nSolving for n={n} points:")
    print("-" * 50)
    
    # Step 1: Build matrix
    print("\nStep 1: Build the discrete Laplacian matrix")
    A = sp.diags([-2*np.ones(n)/(dx**2), np.ones(n-1)/(dx**2), np.ones(n-1)/(dx**2)],
                 [0, 1, -1], shape=(n, n), format='lil')
    print("Matrix A (before BC):")
    print(A.toarray() * dx**2)  # Scale for display
    
    # Step 2: Apply BC
    print("\nStep 2: Apply Dirichlet boundary conditions")
    A[0, :] = 0
    A[0, 0] = 1
    A[-1, :] = 0
    A[-1, -1] = 1
    A = A.tocsr()
    print("Matrix A (after BC):")
    A_display = A.toarray()
    A_display[1:-1, :] *= dx**2  # Scale interior rows for display
    print(A_display)
    
    # Step 3: Set up source
    print("\nStep 3: Set up source vector x")
    x = np.array([0, 1, 1, 1, 0], dtype=float)  # Simple source
    print(f"x = {x}")
    
    # Step 4: Solve
    print("\nStep 4: Solve Au = x using sparse solver")
    u = spsolve(A, x)
    print(f"Solution u = {np.round(u, 4)}")
    
    # Step 5: Verify
    print("\nStep 5: Verify Au = x")
    Au = A.dot(u)
    print(f"Au = {np.round(Au, 4)}")
    print(f"x  = {x}")
    print(f"Error = {np.max(np.abs(Au - x)):.2e}")
    
    print("\n" + "="*80)
    print("KEY POINTS:")
    print("="*80)
    print("\n1. Matrix A is the DISCRETE LAPLACIAN with boundary conditions")
    print("2. It's TRIDIAGONAL (only 3 diagonals have non-zero values)")
    print("3. First and last rows enforce u[0]=0 and u[n-1]=0")
    print("4. spsolve efficiently solves the sparse linear system")
    print("5. The solution u satisfies ∇²u = x in the discrete sense")

def main():
    explain_matrix_A_and_solution()
    show_step_by_step()
    
    print("\n" + "="*80)
    print("SUMMARY:")
    print("="*80)
    print("\n• Matrix A: Discrete Laplacian operator with BC")
    print("• Construction: Tridiagonal with [-2, 1, 0, ...] pattern × 1/dx²")
    print("• Boundary rows: Modified to enforce u=0 at boundaries")
    print("• Solution method: spsolve uses LU decomposition")
    print("• Result: u is the discrete solution to ∇²u = x")

if __name__ == "__main__":
    main()
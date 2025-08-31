import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import matplotlib.patches as mpatches

def visualize_laplacian_construction():
    """
    Visualize how the 1D Laplacian matrix is constructed using finite differences.
    """
    fig = plt.figure(figsize=(16, 12))
    
    # Part 1: Show the finite difference stencil
    ax1 = plt.subplot(3, 2, 1)
    x_points = np.array([0, 1, 2])
    y_points = np.array([0, 0, 0])
    
    ax1.scatter(x_points, y_points, s=200, c=['blue', 'red', 'blue'])
    ax1.annotate('f(i-1)', (0, 0), xytext=(0, 0.3), ha='center', fontsize=12)
    ax1.annotate('f(i)', (1, 0), xytext=(1, 0.3), ha='center', fontsize=12, weight='bold')
    ax1.annotate('f(i+1)', (2, 0), xytext=(2, 0.3), ha='center', fontsize=12)
    
    # Show weights
    ax1.annotate('+1/dx²', (0, 0), xytext=(0, -0.3), ha='center', fontsize=11, color='green')
    ax1.annotate('-2/dx²', (1, 0), xytext=(1, -0.3), ha='center', fontsize=11, color='red', weight='bold')
    ax1.annotate('+1/dx²', (2, 0), xytext=(2, -0.3), ha='center', fontsize=11, color='green')
    
    ax1.set_xlim(-0.5, 2.5)
    ax1.set_ylim(-0.5, 0.5)
    ax1.set_title('Finite Difference Stencil for Second Derivative', fontsize=14, weight='bold')
    ax1.set_xticks([])
    ax1.set_yticks([])
    ax1.axis('off')
    
    # Part 2: Show small example matrix structure
    ax2 = plt.subplot(3, 2, 2)
    n = 6
    dx = 1.0 / (n - 1)
    
    # Create small matrix for visualization
    A_small = sp.diags(
        [-2*np.ones(n)/(dx**2), np.ones(n-1)/(dx**2), np.ones(n-1)/(dx**2)],
        [0, 1, -1],
        shape=(n, n),
        format='dense'
    )
    
    # Visualize the matrix
    im = ax2.imshow(A_small, cmap='RdBu_r', vmin=-np.max(np.abs(A_small)), vmax=np.max(np.abs(A_small)))
    ax2.set_title(f'{n}×{n} Laplacian Matrix Structure', fontsize=14, weight='bold')
    ax2.set_xlabel('Column index j')
    ax2.set_ylabel('Row index i')
    
    # Add grid
    for i in range(n+1):
        ax2.axhline(i-0.5, color='black', linewidth=0.5)
        ax2.axvline(i-0.5, color='black', linewidth=0.5)
    
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    
    # Part 3: Show the mathematical formula
    ax3 = plt.subplot(3, 2, 3)
    ax3.text(0.5, 0.8, 'Continuous Laplacian:', fontsize=14, ha='center', weight='bold')
    ax3.text(0.5, 0.6, r'$\nabla^2 f = \frac{d^2f}{dx^2}$', fontsize=16, ha='center')
    ax3.text(0.5, 0.35, 'Discrete Approximation:', fontsize=14, ha='center', weight='bold')
    ax3.text(0.5, 0.15, r'$\nabla^2 f_i \approx \frac{f_{i-1} - 2f_i + f_{i+1}}{\Delta x^2}$', 
             fontsize=16, ha='center')
    ax3.set_xlim(0, 1)
    ax3.set_ylim(0, 1)
    ax3.axis('off')
    
    # Part 4: Show matrix equation
    ax4 = plt.subplot(3, 2, 4)
    ax4.text(0.5, 0.7, 'Matrix Form: u = Ax', fontsize=16, ha='center', weight='bold')
    ax4.text(0.5, 0.5, 'where A is the Laplacian matrix', fontsize=12, ha='center')
    ax4.text(0.5, 0.35, 'x is the input function', fontsize=12, ha='center')
    ax4.text(0.5, 0.2, 'u is the second derivative (Laplacian)', fontsize=12, ha='center')
    ax4.set_xlim(0, 1)
    ax4.set_ylim(0, 1)
    ax4.axis('off')
    
    # Part 5: Show sparsity pattern for larger matrix
    ax5 = plt.subplot(3, 2, 5)
    n_large = 50
    A_large = sp.diags([-2*np.ones(n_large), np.ones(n_large-1), np.ones(n_large-1)],
                       [0, 1, -1], shape=(n_large, n_large), format='csr')
    ax5.spy(A_large, markersize=2)
    ax5.set_title(f'Sparsity Pattern ({n_large}×{n_large} matrix)', fontsize=14, weight='bold')
    ax5.set_xlabel('Column index')
    ax5.set_ylabel('Row index')
    
    # Part 6: Show actual values for a row
    ax6 = plt.subplot(3, 2, 6)
    row_idx = n // 2
    row_values = np.array(A_small[row_idx, :]).flatten()
    x_pos = np.arange(n)
    colors = ['green' if val > 0 else 'red' if val < 0 else 'gray' for val in row_values]
    bars = ax6.bar(x_pos, row_values, color=colors, alpha=0.7)
    ax6.set_title(f'Matrix Row {row_idx} Values (Interior Point)', fontsize=14, weight='bold')
    ax6.set_xlabel('Column index')
    ax6.set_ylabel(f'Value × dx²')
    ax6.grid(True, alpha=0.3)
    
    # Add value labels on bars
    for bar, val in zip(bars, row_values):
        if val != 0:
            height = bar.get_height()
            ax6.text(bar.get_x() + bar.get_width()/2., height,
                    f'{val*dx**2:.1f}', ha='center', va='bottom' if height > 0 else 'top')
    
    plt.suptitle('1D Laplacian Matrix Construction (Finite Differences)', fontsize=16, weight='bold')
    plt.tight_layout()
    plt.savefig('laplacian_matrix_explanation.png', dpi=150, bbox_inches='tight')
    print("Saved: laplacian_matrix_explanation.png")
    plt.close()

def show_matrix_details():
    """
    Print detailed explanation of matrix construction.
    """
    print("="*70)
    print("HOW THE LAPLACIAN MATRIX A IS CONSTRUCTED")
    print("="*70)
    
    print("\n1. THE LAPLACIAN OPERATOR:")
    print("-" * 40)
    print("   - In calculus: ∇²f = d²f/dx² (second derivative)")
    print("   - Physical meaning: Measures curvature or diffusion")
    print("   - Positive values: function curves upward (∪)")
    print("   - Negative values: function curves downward (∩)")
    print("   - Zero: straight line (no curvature)")
    
    print("\n2. FINITE DIFFERENCE APPROXIMATION:")
    print("-" * 40)
    print("   Taylor series expansion gives us:")
    print("   f''(x) ≈ [f(x-dx) - 2f(x) + f(x+dx)] / dx²")
    print("\n   This is a 3-point stencil:")
    print("   • Left neighbor:   weight = +1/dx²")
    print("   • Center point:    weight = -2/dx²")
    print("   • Right neighbor:  weight = +1/dx²")
    
    print("\n3. MATRIX STRUCTURE (Tridiagonal):")
    print("-" * 40)
    
    # Show example for n=5
    n = 5
    dx = 1.0 / (n - 1)
    scale = 1.0 / (dx**2)
    
    print(f"\n   Example with n={n} points, dx={dx:.3f}:")
    print(f"   Scaling factor: 1/dx² = {scale:.1f}")
    print("\n   Matrix A (scaled by dx² for clarity):")
    print("        ⎡ -2   1   0   0   0 ⎤")
    print("        ⎢  1  -2   1   0   0 ⎥")
    print("   A =  ⎢  0   1  -2   1   0 ⎥ × (1/dx²)")
    print("        ⎢  0   0   1  -2   1 ⎥")
    print("        ⎣  0   0   0   1  -2 ⎦")
    
    print("\n4. BOUNDARY CONDITIONS:")
    print("-" * 40)
    print("   Dirichlet BC: Fixed values at boundaries")
    print("   - First row:  [1, 0, 0, ...] → u[0] = boundary value")
    print("   - Last row:   [..., 0, 0, 1] → u[n-1] = boundary value")
    print("\n   Neumann BC: Fixed derivatives at boundaries")
    print("   - Modified stencil at boundaries")
    
    print("\n5. OPERATION u = Ax:")
    print("-" * 40)
    print("   For each interior point i:")
    print("   u[i] = (x[i-1] - 2*x[i] + x[i+1]) / dx²")
    print("\n   This computes the discrete second derivative at each point!")
    
    # Create example
    print("\n6. EXAMPLE CALCULATION:")
    print("-" * 40)
    x_test = np.array([0, 0.25, 0.5, 0.75, 1.0])
    f_test = x_test**2  # Simple parabola
    print(f"   Input function: f(x) = x²")
    print(f"   Points: {x_test}")
    print(f"   Values: {f_test}")
    
    # Apply Laplacian (interior points only for simplicity)
    laplacian = np.zeros(5)
    for i in range(1, 4):
        laplacian[i] = (f_test[i-1] - 2*f_test[i] + f_test[i+1]) / (dx**2)
    
    print(f"\n   Computed Laplacian: {laplacian}")
    print(f"   Analytical d²/dx²(x²) = 2 everywhere")
    print(f"   Error at interior points: ~{np.mean(np.abs(laplacian[1:4] - 2)):.3f}")
    
    print("\n" + "="*70)

def main():
    """
    Generate comprehensive explanation of Laplacian matrix construction.
    """
    show_matrix_details()
    visualize_laplacian_construction()
    
    print("\nVisualization saved as 'laplacian_matrix_explanation.png'")
    print("This shows:")
    print("  1. The finite difference stencil")
    print("  2. Matrix structure for small system")
    print("  3. Mathematical formulation")
    print("  4. Matrix equation explanation")
    print("  5. Sparsity pattern for larger matrix")
    print("  6. Actual row values showing the stencil")

if __name__ == "__main__":
    main()
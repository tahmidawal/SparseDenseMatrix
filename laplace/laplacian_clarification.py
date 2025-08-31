import numpy as np
import scipy.sparse as sp
import matplotlib.pyplot as plt

def demonstrate_forward_vs_inverse():
    """
    Clearly demonstrate what we're solving in u = Ax vs inverse problem
    """
    print("="*70)
    print("CLARIFICATION: WHAT ARE WE SOLVING?")
    print("="*70)
    
    print("\n1. THE FORWARD PROBLEM (what we're currently doing):")
    print("-" * 50)
    print("   GIVEN:  x = function values at grid points")
    print("   COMPUTE: u = Ax = SECOND DERIVATIVE of x")
    print("   This is: APPLYING the Laplacian operator")
    print("\n   Example: x = sin(2πt)")
    print("            u = Ax = -4π²sin(2πt) [the second derivative]")
    
    print("\n2. THE INVERSE PROBLEM (Poisson equation - NOT what we're doing):")
    print("-" * 50)
    print("   GIVEN:  u = source term/forcing function")
    print("   SOLVE:  Ax = u  →  x = A⁻¹u")
    print("   This is: SOLVING the Poisson equation ∇²x = u")
    print("\n   Example: u = heat source distribution")
    print("            x = resulting temperature distribution")
    
    print("\n" + "="*70)
    print("WHAT IS THE MATRIX A?")
    print("="*70)
    
    print("\nA is the DISCRETE LAPLACIAN OPERATOR (second derivative operator)")
    print("It approximates d²/dx² using finite differences:")
    
    n = 7
    dx = 1.0 / (n - 1)
    
    print(f"\nFor n={n} points with spacing dx={dx:.3f}:")
    print("\nEach row of A implements the finite difference formula:")
    print("   d²f/dx²|ᵢ ≈ [f(i-1) - 2*f(i) + f(i+1)] / dx²")
    
    print("\nMatrix structure (ignoring boundaries):")
    print("        col:  0    1    2    3    4    5    6")
    print("   row 0:  [ -2    1    0    0    0    0    0 ] × 1/dx²")
    print("   row 1:  [  1   -2    1    0    0    0    0 ] × 1/dx²")
    print("   row 2:  [  0    1   -2    1    0    0    0 ] × 1/dx²")
    print("   row 3:  [  0    0    1   -2    1    0    0 ] × 1/dx²")
    print("     ...")
    
    print("\n" + "="*70)
    print("CONCRETE EXAMPLE:")
    print("="*70)
    
    # Create example
    n = 100
    x_grid = np.linspace(0, 1, n)
    dx = x_grid[1] - x_grid[0]
    
    # Create function x = sin(2πt)
    k = 2
    x = np.sin(k * np.pi * x_grid)
    
    # Expected second derivative
    u_analytical = -(k * np.pi)**2 * np.sin(k * np.pi * x_grid)
    
    # Build Laplacian matrix
    A = sp.diags([-2*np.ones(n)/(dx**2), np.ones(n-1)/(dx**2), np.ones(n-1)/(dx**2)],
                 [0, 1, -1], shape=(n, n), format='csr')
    
    # Compute u = Ax (the second derivative)
    u_numerical = A.dot(x)
    
    print(f"\nInput function x: sin({k}πt)")
    print(f"Analytical second derivative: -{k}²π² sin({k}πt)")
    
    print(f"\nAt t=0.5:")
    mid_idx = n // 2
    print(f"  x[{mid_idx}] = {x[mid_idx]:.6f}")
    print(f"  u[{mid_idx}] (numerical) = {u_numerical[mid_idx]:.6f}")
    print(f"  u[{mid_idx}] (analytical) = {u_analytical[mid_idx]:.6f}")
    print(f"  Error: {abs(u_numerical[mid_idx] - u_analytical[mid_idx]):.2e}")
    
    # Visualize
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Plot 1: Input function x
    axes[0, 0].plot(x_grid, x, 'b-', linewidth=2)
    axes[0, 0].set_title('INPUT: x = sin(2πt)', fontsize=14, weight='bold')
    axes[0, 0].set_xlabel('Position t')
    axes[0, 0].set_ylabel('x(t)')
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].axhline(y=0, color='k', linestyle='-', alpha=0.2)
    
    # Plot 2: Output u = Ax (second derivative)
    axes[0, 1].plot(x_grid, u_numerical, 'r-', linewidth=2, label='u = Ax (numerical)')
    axes[0, 1].plot(x_grid, u_analytical, 'g--', linewidth=1.5, label='Analytical d²x/dt²')
    axes[0, 1].set_title('OUTPUT: u = Ax = d²x/dt²', fontsize=14, weight='bold')
    axes[0, 1].set_xlabel('Position t')
    axes[0, 1].set_ylabel('u(t) = Second Derivative')
    axes[0, 1].grid(True, alpha=0.3)
    axes[0, 1].axhline(y=0, color='k', linestyle='-', alpha=0.2)
    axes[0, 1].legend()
    
    # Plot 3: Show what A does graphically
    axes[1, 0].text(0.5, 0.9, 'What Matrix A Does:', fontsize=16, ha='center', weight='bold', 
                    transform=axes[1, 0].transAxes)
    axes[1, 0].text(0.5, 0.7, 'A × x = u', fontsize=20, ha='center', 
                    transform=axes[1, 0].transAxes)
    axes[1, 0].text(0.5, 0.5, '↓', fontsize=30, ha='center', 
                    transform=axes[1, 0].transAxes)
    axes[1, 0].text(0.5, 0.3, 'Laplacian × (function) = (second derivative)', fontsize=14, ha='center',
                    transform=axes[1, 0].transAxes)
    axes[1, 0].text(0.5, 0.1, 'd²/dt² × sin(2πt) = -4π²sin(2πt)', fontsize=14, ha='center',
                    transform=axes[1, 0].transAxes, style='italic')
    axes[1, 0].axis('off')
    
    # Plot 4: Physical interpretation
    axes[1, 1].text(0.5, 0.85, 'Physical Meaning:', fontsize=16, ha='center', weight='bold',
                    transform=axes[1, 1].transAxes)
    
    interpretations = [
        '• Curvature: How much the function bends',
        '• Heat equation: Rate of heat diffusion',
        '• Wave equation: Acceleration of displacement',
        '• Elasticity: Stress distribution',
        '',
        'Positive u → Function curves upward ∪',
        'Negative u → Function curves downward ∩',
        'Zero u → Straight line (no curvature)'
    ]
    
    for i, text in enumerate(interpretations):
        y_pos = 0.65 - i * 0.08
        weight = 'bold' if text.startswith('•') else 'normal'
        axes[1, 1].text(0.1, y_pos, text, fontsize=12, transform=axes[1, 1].transAxes, weight=weight)
    
    axes[1, 1].axis('off')
    
    plt.suptitle('The Forward Laplacian Problem: u = Ax', fontsize=18, weight='bold')
    plt.tight_layout()
    plt.savefig('laplacian_clarification.png', dpi=150, bbox_inches='tight')
    print("\nVisualization saved as 'laplacian_clarification.png'")
    plt.close()
    
    print("\n" + "="*70)
    print("SUMMARY:")
    print("="*70)
    print("\n• We are COMPUTING the second derivative (forward problem)")
    print("• Input x: Function values at grid points")
    print("• Output u = Ax: Second derivative values at those points")
    print("• Matrix A: Discrete Laplacian operator (d²/dx² approximation)")
    print("• NOT solving an equation, just applying an operator!")

def show_different_problems():
    """
    Show the difference between different problem types
    """
    print("\n" + "="*70)
    print("DIFFERENT TYPES OF PROBLEMS:")
    print("="*70)
    
    print("\n1. FORWARD PROBLEM (Differentiation) - What we're doing:")
    print("-" * 50)
    print("   Given: f(x) = x²")
    print("   Find:  f''(x) = ?")
    print("   Answer: f''(x) = 2")
    print("   Matrix form: u = Ax where A is differentiation operator")
    
    print("\n2. INVERSE PROBLEM (Integration/Poisson equation):")
    print("-" * 50)
    print("   Given: f''(x) = 2")
    print("   Find:  f(x) = ?")
    print("   Answer: f(x) = x² + Cx + D (needs boundary conditions)")
    print("   Matrix form: Solve Ax = u for x")
    
    print("\n3. EIGENVALUE PROBLEM (Vibration modes):")
    print("-" * 50)
    print("   Find: Functions where Ax = λx")
    print("   These are special functions where the Laplacian")
    print("   just scales them by a constant λ")
    print("   Example: sin(nπx) are eigenfunctions with λ = -(nπ)²")

def main():
    demonstrate_forward_vs_inverse()
    show_different_problems()
    
    print("\n" + "="*70)
    print("KEY TAKEAWAY:")
    print("="*70)
    print("\nWe are using u = Ax to COMPUTE DERIVATIVES, not solve equations!")
    print("A is a differentiation operator, not a system to be solved.")
    print("This is numerical differentiation using finite differences.")

if __name__ == "__main__":
    main()
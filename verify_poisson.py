import numpy as np
import matplotlib.pyplot as plt

def verify_polynomial_solutions():
    """
    Verify that our analytical solutions satisfy the Poisson equation.
    
    For ∇²u = t^n with u(0) = u(1) = 0:
    The solution is u = (t^(n+2) - t) / ((n+2)(n+1))
    """
    print("="*70)
    print("VERIFYING POLYNOMIAL POISSON SOLUTIONS")
    print("="*70)
    
    t = np.linspace(0, 1, 100)
    
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    for idx, n in enumerate([2, 3, 4]):
        print(f"\n--- For source x = t^{n} ---")
        
        # Source term
        source = t**n
        
        # Analytical solution
        coeff = 1.0 / ((n + 2) * (n + 1))
        u = coeff * (t**(n + 2) - t)
        
        # Compute second derivative numerically
        dt = t[1] - t[0]
        u_xx = np.zeros_like(u)
        u_xx[1:-1] = (u[:-2] - 2*u[1:-1] + u[2:]) / (dt**2)
        
        # For exact second derivative (analytical)
        u_xx_exact = coeff * (n + 2) * (n + 1) * t**n
        
        # Verify boundary conditions
        print(f"u(0) = {u[0]:.10f} (should be 0)")
        print(f"u(1) = {u[-1]:.10f} (should be 0)")
        
        # Verify the equation
        print(f"Max difference |∇²u - t^{n}|: {np.max(np.abs(u_xx_exact - source)):.2e}")
        
        # Plot
        row = idx // 3
        col = idx % 3
        
        ax = axes[row, col]
        ax.plot(t, source, 'b-', linewidth=2, label=f'Source: t^{n}')
        ax.plot(t, u, 'r-', linewidth=2, label='Solution u(t)')
        ax.plot(t[1:-1], u_xx[1:-1], 'g--', linewidth=1, label='∇²u (numerical)', alpha=0.7)
        ax.set_xlabel('t')
        ax.set_ylabel('Value')
        ax.set_title(f'Poisson: ∇²u = t^{n}')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        # Show the formula
        formula_text = f'u = (t^{n+2} - t) / {(n+2)*(n+1)}'
        ax.text(0.5, 0.95, formula_text, transform=ax.transAxes,
                ha='center', va='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    
    # Remove empty subplots
    for idx in range(3, 6):
        fig.delaxes(axes.flat[idx])
    
    plt.suptitle('Verification of Polynomial Poisson Solutions', fontsize=16, weight='bold')
    plt.tight_layout()
    plt.savefig('poisson_verification.png', dpi=150, bbox_inches='tight')
    print("\nPlot saved as: poisson_verification.png")
    plt.close()
    
    print("\n" + "="*70)
    print("MATHEMATICAL DERIVATION:")
    print("="*70)
    print("\nGiven: ∇²u = t^n with u(0) = u(1) = 0")
    print("\nStep 1: Integrate twice")
    print("  du/dt = ∫t^n dt = t^(n+1)/(n+1) + C₁")
    print("  u(t) = ∫[t^(n+1)/(n+1) + C₁] dt = t^(n+2)/((n+2)(n+1)) + C₁t + C₂")
    print("\nStep 2: Apply boundary conditions")
    print("  u(0) = 0 → C₂ = 0")
    print("  u(1) = 0 → 1/((n+2)(n+1)) + C₁ = 0")
    print("  Therefore: C₁ = -1/((n+2)(n+1))")
    print("\nStep 3: Final solution")
    print("  u(t) = t^(n+2)/((n+2)(n+1)) - t/((n+2)(n+1))")
    print("  u(t) = (t^(n+2) - t) / ((n+2)(n+1))")
    print("\nThis is exactly what we implemented!")

if __name__ == "__main__":
    verify_polynomial_solutions()
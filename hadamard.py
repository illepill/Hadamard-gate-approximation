import numpy as np
import scipy.optimize as scop


def f(eta: float) -> float:
    """
    The function f as defined in Erik's paper.

    Parameters
    ----------
    eta : float
        Parameter.

    Returns
    -------
    out : float
        f(eta).

    """
    return 1 + np.exp(-1j*eta)


def U(theta: float, phi: float, alpha: float, beta: float, eta: float) -> np.ndarray:
    """
    The matrix U as defined in Erik's paper.

    Parameters
    ----------
    theta : float
        Parameter theta.

    phi : float
        Parameter phi.

    alpha : float
        Parameter alpha.

    beta : float
        Parameter beta

    eta : float
        Parameter eta.

    Returns
    -------
    out : ndarray
        Matrix U for the given parameter values.

    """

    f_eta = f(eta)

    U = np.zeros((3, 3), dtype=complex)

    # Row 1
    U[0, 0] = 1 - f_eta * np.sin(theta)**2 * np.cos(phi)**2
    U[0, 1] = -f_eta * np.exp(1j * alpha) * np.sin(theta)**2 * np.sin(phi) * np.cos(phi)
    U[0, 2] = -f_eta * np.exp(1j * beta) * np.sin(theta) * np.cos(theta) * np.cos(phi)

    # Row 2
    U[1, 0] = -f_eta * np.exp(-1j * alpha) * np.sin(theta)**2 * np.sin(phi) * np.cos(phi)
    U[1, 1] = 1 - f_eta * np.sin(theta)**2 * np.sin(phi)**2
    U[1, 2] = -f_eta * np.exp(1j * (beta - alpha)) * np.sin(theta) * np.cos(theta) * np.sin(phi)

    # Row 3
    U[2, 0] = -f_eta * np.exp(-1j * beta) * np.sin(theta) * np.cos(theta) * np.cos(phi)
    U[2, 1] = -f_eta * np.exp(-1j * (beta - alpha)) * np.sin(theta) * np.cos(theta) * np.sin(phi)
    U[2, 2] = 1 - f_eta * np.cos(theta)**2

    return U


def objective(params: list[float]) -> float:
    """
    The objective function of the given minimization problem where we minimize the Frobenius norm of U'*U - H_3.
    H_3 is the 3x3 Hadamard gate.

    Parameters
    ----------
    params : list[float]
        The initial guesses of the parameters for the two matrices.

    Returns
    -------
    norm : float
        The frobenius norm of U'*U - H_3
    """
    
    U_1 = U(*params[:5])
    U_2 = U(*params[5:])

    U_sq = U_1@U_2

    # Hadamard gate.
    H_3 = (1/np.sqrt(3))*np.array([[1, 1, 1],
        [1, np.exp(np.pi*2j/3), np.exp(np.pi*4j/3)],
        [1, np.exp(np.pi*4j/3), np.exp(np.pi*2j/3)]])

    norm = np.linalg.norm(U_sq - H_3, 'fro')

    return norm


def main():

    # Make initial guess for the two matrices U1, U2. Parameters ordered as: theta, phi, alpha, beta, eta.
    U1_guess = [1, 1, 0, 1, 0]
    U2_guess = [1, 1, 0, 1, 0]

    # Collect the two lists into one.
    init_guess = U1_guess + U2_guess

    # Solve minimization problem using conjugate-gradient.
    result = scop.minimize(objective, init_guess, method='cg', tol=1e-16)

    optimized_params = result.x

    # Print parameters
    print("Optimized Parameters:")
    print(optimized_params)

    print("Resulting matrix:")
    print(U(*optimized_params[:5])@U(*optimized_params[5:]))

    print("Determinants of numerical Hadamard:")
    print(np.linalg.det(U(*optimized_params[:5])@U(*optimized_params[5:])))


if __name__ == "__main__":
    main()
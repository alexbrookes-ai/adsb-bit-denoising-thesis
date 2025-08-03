import matplotlib.pyplot as plt
import numpy as np

def plot_scatter_time_series(target, prediction, label="Latitude", time_step=0.5):
    """
    Plots predicted vs. target values over time.

    Args:
        target: Array-like of true float values
        prediction: Array-like of predicted float values
        label: Label for y-axis (e.g., "Latitude")
        time_step: Sampling interval in seconds (default: 0.5)
    """
    time = np.arange(0, len(target) * time_step, time_step)

    plt.figure(figsize=(10, 4))
    plt.scatter(time, target, color='red', label='Target', alpha=0.5)
    plt.scatter(time, prediction, color='blue', label='Denoised', alpha=0.5)
    plt.xlabel('Time (s)')
    plt.ylabel(label)
    plt.title(f'Denoised vs Target {label} Over Time')
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.show()

def plot_residuals(target, prediction):
    """
    Plots residuals (target - prediction) vs prediction.
    """
    residuals = np.array(target) - np.array(prediction)
    plt.figure(figsize=(10, 4))
    plt.scatter(prediction, residuals, alpha=0.5)
    plt.axhline(0, color='red', linestyle='--')
    plt.xlabel('Predicted')
    plt.ylabel('Residual (Target - Predicted)')
    plt.title('Residuals Plot')
    plt.grid(True)
    plt.tight_layout()
    plt.show()

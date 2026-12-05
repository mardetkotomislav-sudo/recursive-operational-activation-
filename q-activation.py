import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt
from collections import deque
import time

class RealTimeQMonitor:
    """
    Real-time implementation of the Extended Model of Recursive Operational Activation.
    Designed for streaming data (e.g., EEG, EKG, or AI activations).
    """
    def __init__(self, C_min=0.3, R_min=0.05, g0=0.5, lam=2.0, kappa=3.0, window_size=100):
        self.C_min = C_min
        self.R_min = R_min
        self.g0 = g0
        self.lam = lam
        self.kappa = kappa
        
        # Buffers for sliding windows
        self.window_size = window_size
        self.data_buffer = deque(maxlen=window_size)
        
        # History for plotting
        self.q_history = deque(maxlen=1000)

    def _filter_signal(self, data):
        """Optional: Low-pass filter to remove high-frequency noise from EEG."""
        if len(data) < 15: 
            return data # Too short for filtering
        # Adjust fs based on your actual sampling rate
        b, a = butter(4, 0.1, btype='low', fs=100) 
        return filtfilt(b, a, data)

    def _calculate_C(self, window):
        """Coherence: How synchronized the channels are (0 to 1)."""
        if len(window) < 2: return 0.0
        # Calculate correlation between channels
        corr_matrix = np.corrcoef(window)
        # Take the mean of the upper triangle (excluding diagonal)
        mean_corr = np.mean(corr_matrix[np.triu_indices_from(corr_matrix, k=1)])
        return np.clip(mean_corr, 0, 1)

    def _calculate_R(self, window):
        """Residual: How much the actual signal deviates from prediction (0 to 1)."""
        if len(window) < 2: return 0.0
        # Simple prediction: assume next sample is same as previous
        # In a real system, this would be a Kalman filter or a neural network.
        pred = np.roll(window, 1, axis=1)
        error = np.mean(np.abs(window - pred))
        return np.clip(error, 0, 1)

    def _calculate_gI(self, window):
        """Regulation: Signal-to-noise ratio as a proxy for metacognition (0 to 1)."""
        if len(window) < 2: return 0.0
        signal_power = np.var(window)
        noise_power = np.mean(np.abs(np.diff(window, axis=1)))
        if noise_power < 1e-6: return 1.0
        snr = signal_power / noise_power
        # Sigmoid normalization
        return 1.0 / (1.0 + np.exp(-snr + 1))

    def _calculate_q_target(self, C, R, gI):
        """The core formula."""
        theta_C = 1.0 if C > self.C_min else 0.0
        theta_R = 1.0 if R > self.R_min else 0.0
        saturation = 1.0 - np.exp(-self.lam * R)
        sigmoid = 1.0 + np.exp(-self.kappa * (gI - self.g0))
        return theta_C * theta_R * saturation / sigmoid

    def update(self, new_data_point):
        """
        Receives a new data sample (e.g., 3 channels) and returns the current Q_target.
        This is the function a hardware device would call every millisecond.
        """
        # Append new sample to buffer
        self.data_buffer.append(new_data_point)
        
        # Wait until buffer is full
        if len(self.data_buffer) < self.window_size:
            return 0.0, 0.0, 0.0, 0.0
        
        # Convert to numpy array for easier math
        window = np.array(self.data_buffer).T # Shape: (channels, time)
        
        # 1. Calculate variables
        C = self._calculate_C(window)
        R = self._calculate_R(window)
        gI = self._calculate_gI(window)
        
        # 2. Calculate Q
        Q = self._calculate_q_target(C, R, gI)
        
        # Store for history
        self.q_history.append(Q)
        
        return Q, C, R, gI

    def get_history(self):
        return np.array(self.q_history)

# ==========================================
# REAL-TIME SIMULATION
# ==========================================
if __name__ == "__main__":
    print("Starting real-time monitor simulation...")
    
    monitor = RealTimeQMonitor(window_size=100)
    
    # Simulate 10 seconds of data (e.g., 100 Hz = 1000 samples)
    total_samples = 1000
    channels = 3
    
    # Setup plotting
    plt.ion() # Interactive mode
    fig, ax = plt.subplots(figsize=(10, 5))
    line, = ax.plot([], [], color='blue', linewidth=2)
    ax.set_ylim(-0.05, 1.0)
    ax.set_xlim(0, total_samples)
    ax.set_title('Real-Time Q-Activation Monitor')
    ax.set_xlabel('Samples')
    ax.set_ylabel('Q_target')
    ax.grid(True, alpha=0.3)
    
    q_plot_data = []
    
    # Generate data
    np.random.seed(42)
    
    for i in range(total_samples):
        # Simulate state change at 50% of the time
        if i < 500:
            # Waking state: Synchronized waves
            sample = np.sin(2 * np.pi * 10 * (i/100)) + np.random.normal(0, 0.1, channels)
        else:
            # Anesthesia/Chaos: Noise
            sample = np.random.normal(0, 1.5, channels)
            
        # Feed the monitor
        Q, C, R, gI = monitor.update(sample)
        q_plot_data.append(Q)
        
        # Update plot every 10 samples
        if i % 10 == 0:
            line.set_data(range(len(q_plot_data)), q_plot_data)
            fig.canvas.draw()
            fig.canvas.flush_events()
            
            # Print to console every 100 samples
            if i % 100 == 0:
                print(f"Sample {i}: Q={Q:.3f} | C={C:.3f} | R={R:.3f} | gI={gI:.3f}")
                
            time.sleep(0.001) # Simulate a small delay

    plt.ioff()
    print("Simulation complete.")
    plt.show()
import numpy as np

class SleepGuardianHMM:
    def __init__(self, baseline_spo2=96.0):
        # 1. State Space: 7-State HMM (indices 0-6)
        # 0:N1 | 1:N2 | 2:N3 | 3:Trans | 4:REM | 5:Wake | 6:Distress
        self.states = ["N1", "N2", "N3", "Trans", "REM", "Wake", "Distress"]
        self.n_states = len(self.states)

        # 2. Sensor Parameters — single source of truth for all rules
        self.baseline_spo2 = baseline_spo2
        self.drop_threshold = 4.0          # Primary Rule: ≥4% SpO2 drop → State 6 (idx 6)

        # 3. Transition Probability Matrix (uniform prior; replace via update_model_weights)
        self.transition_matrix = np.full((self.n_states, self.n_states), 1 / self.n_states)

        # 4. JITAI Thresholds
        self.distress_threshold = 0.20     # Markov P(Distress) threshold for preemptive nudge
        self.wake_jitai_seconds = 900      # 15 min × 60 s — Stimulus Control threshold

        # 5. Stateful Wake-Duration Tracker (persists across loop iterations)
        self._wake_consecutive_seconds = 0

    # ------------------------------------------------------------------
    # SENSOR GATE: Physical distress rules (4% drop + prone positioning)
    # ------------------------------------------------------------------
    def check_sensors(self, current_spo2, head_pos):
        """
        Primary Rule enforcement.
        Returns True if SpO2 drops ≥ drop_threshold from baseline OR
        head position is prone — either triggers State 6 (Distress, idx 6).
        """
        actual_drop = self.baseline_spo2 - current_spo2
        if actual_drop >= self.drop_threshold or head_pos == "prone":
            return True
        return False

    # ------------------------------------------------------------------
    # JITAI: Stimulus Control — Wake ≥ 15 min
    # ------------------------------------------------------------------
    def update_wake_duration(self, current_stage_idx):
        """
        Call once per second in the monitoring loop.
        Increments wake counter when in State 5 (Wake, idx 5).
        Resets counter on any other state.
        Returns True and elapsed seconds if JITAI threshold is crossed.
        """
        WAKE_IDX = 5
        if current_stage_idx == WAKE_IDX:
            self._wake_consecutive_seconds += 1
            if self._wake_consecutive_seconds >= self.wake_jitai_seconds:
                return True, self._wake_consecutive_seconds
        else:
            self._wake_consecutive_seconds = 0
        return False, self._wake_consecutive_seconds

    def reset_wake_counter(self):
        """Manually reset wake duration (e.g., after JITAI alert acknowledged)."""
        self._wake_consecutive_seconds = 0

    # ------------------------------------------------------------------
    # MARKOV PREDICTION: Probabilistic distress forecasting
    # ------------------------------------------------------------------
    def predict_distress(self, current_state_idx):
        """
        Reads P(Distress | current_state) from the transition matrix (column 6).
        Returns (bool: at_risk, float: probability).
        """
        prob_distress = self.transition_matrix[current_state_idx][6]
        return prob_distress > self.distress_threshold, prob_distress

    # ------------------------------------------------------------------
    # MODEL UPDATE: Replace uniform prior with empirical MESA/NSRR data
    # ------------------------------------------------------------------
    def update_model_weights(self, real_data_matrix):
        """
        Accepts a (7×7) row-stochastic numpy array from MESA/NSRR PSG data.
        Each row must sum to 1.0.
        """
        matrix = np.array(real_data_matrix)
        assert matrix.shape == (self.n_states, self.n_states), \
            f"Matrix must be ({self.n_states}, {self.n_states})"
        assert np.allclose(matrix.sum(axis=1), 1.0), \
            "Each row of the transition matrix must sum to 1.0"
        self.transition_matrix = matrix
        print("AI Brain updated with real-world sleep data.")

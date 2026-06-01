import numpy as np
import pandas as pd
from sleep_ai_engine import SleepGuardianHMM

# =============================================================================
# 1. INITIALIZE THE SYSTEM
#    All parameters (baseline, drop threshold, JITAI timings) live inside
#    SleepGuardianHMM — no module-level duplicates.
# =============================================================================
ai_brain = SleepGuardianHMM(baseline_spo2=96.0)


def run_real_time_analysis(current_spo2, head_pos, current_stage_idx):
    """
    Per-second monitoring loop body.

    Priority order:
      A. Sensor gate  — 4% SpO2 drop or prone position  → TRIGGER_VIBRATION
      B. Wake JITAI   — Wake (idx 5) for ≥ 15 min       → STIMULUS_CONTROL_ALERT
      C. Markov gate  — P(Distress | state) > 20%        → PREEMPTIVE_NUDGE
      D. Default                                          → CONTINUE_MONITORING
    """
    print(f"\n--- Analyzing Second: SpO2 {current_spo2}% | Position: {head_pos} "
          f"| Stage idx: {current_stage_idx} ---")

    # ------------------------------------------------------------------
    # STEP A: Physical Distress — Primary Rule (4% drop) + Positional Rule
    # Delegates entirely to ai_brain.check_sensors(); no duplicated thresholds.
    # ------------------------------------------------------------------
    if ai_brain.check_sensors(current_spo2, head_pos):
        drop = ai_brain.baseline_spo2 - current_spo2
        if drop >= ai_brain.drop_threshold:
            print(f"ALERT: {drop:.1f}% SpO2 drop detected (baseline "
                  f"{ai_brain.baseline_spo2}%). → State 6 (Distress).")
        if head_pos == "prone":
            print("ALERT: Prone position detected — high obstruction risk. → State 6 (Distress).")
        return "TRIGGER_VIBRATION"

    # ------------------------------------------------------------------
    # STEP B: JITAI Stimulus Control — Wake ≥ 15 consecutive minutes
    # State counter lives inside ai_brain; persists across calls.
    # ------------------------------------------------------------------
    jitai_triggered, elapsed = ai_brain.update_wake_duration(current_stage_idx)
    if jitai_triggered:
        elapsed_min = elapsed / 60
        print(f"JITAI: Wake duration {elapsed_min:.1f} min ≥ 15 min threshold. "
              f"Stimulus Control: GET OUT OF BED.")
        ai_brain.reset_wake_counter()   # Reset after alert fires
        return "STIMULUS_CONTROL_ALERT"

    # ------------------------------------------------------------------
    # STEP C: Markov Prediction — probabilistic distress forecast
    # ------------------------------------------------------------------
    is_at_risk, probability = ai_brain.predict_distress(current_stage_idx)
    if is_at_risk:
        print(f"PREDICTION: P(Distress | state_{current_stage_idx}) = "
              f"{probability * 100:.1f}% > {ai_brain.distress_threshold * 100:.0f}% threshold.")
        return "PREEMPTIVE_NUDGE"

    return "CONTINUE_MONITORING"


# =============================================================================
# 2. SIMULATE — 1-second interval sequence
#    Extended to test the Wake JITAI: 901 consecutive Wake seconds fires alert.
# =============================================================================
def build_simulation():
    """Returns a list of per-second sensor snapshots."""
    data = []

    # Normal wake baseline
    data.append({"spo2": 96.0, "pos": "normal", "stage": 5})

    # Transition to N1
    data.append({"spo2": 95.5, "pos": "normal", "stage": 0})

    # 4% SpO2 drop — PRIMARY RULE fires
    data.append({"spo2": 92.0, "pos": "normal", "stage": 0})

    # Prone position — POSITIONAL RULE fires
    data.append({"spo2": 94.0, "pos": "prone",  "stage": 1})

    # Wake JITAI test: 901 seconds of continuous Wake (idx=5) at normal SpO2
    # Alert should fire on second 900 (0-indexed), then counter resets.
    data += [{"spo2": 96.0, "pos": "normal", "stage": 5}] * 901

    return data


# =============================================================================
# 3. EXECUTE
# =============================================================================
simulation_data = build_simulation()

for i, second in enumerate(simulation_data):
    action = run_real_time_analysis(
        current_spo2=second["spo2"],
        head_pos=second["pos"],
        current_stage_idx=second["stage"]
    )
    print(f"ACTION TAKEN: {action}")

    # Suppress per-second noise for the long Wake block after alert fires
    if action == "STIMULUS_CONTROL_ALERT":
        print(f"\n[Simulation: JITAI fired at second {i}. Halting wake block early.]\n")
        break

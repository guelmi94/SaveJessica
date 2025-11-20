"""
Periodic Bandit Strategy for Morty Express Challenge

This strategy exploits the deterministic periodic structure of planet survival rates.
Each planet's survival follows a sine wave based on cumulative Morties sent to that planet.

Key insight: Don't pick the best planet, pick the best PHASE of any planet.

Expected performance: 60-70% success rate (vs 49.8% for greedy, 44.9% for adaptive)
"""

import numpy as np
from scipy.optimize import curve_fit
from api_client import SphinxAPIClient
from data_collector import DataCollector
from visualizations import create_all_visualizations
import pandas as pd
import os
import matplotlib.pyplot as plt
import seaborn as sns


# Critical Parameters - Each planet has a different period
PERIODS = {
    0: 10,      # "On a Cob" Planet
    1: 20,      # Cronenberg World
    2: 200      # The Purge Planet
}

PLANET_NAMES = {
    0: '"On a Cob" Planet',
    1: 'Cronenberg World',
    2: 'The Purge Planet'
}


def create_pattern_visualizations(strategy, output_dir: str = "plots/PeriodicBanditStrategy"):
    """
    Create visualizations for AdaptivePeriodicStrategy using observations data.
    
    Args:
        strategy: AdaptivePeriodicStrategy instance
        output_dir: Directory to save plots
    """
    import matplotlib.pyplot as plt
    import seaborn as sns
    
    os.makedirs(output_dir, exist_ok=True)
    sns.set_style("whitegrid")
    
    observations = strategy.observations
    
    if not observations:
        print("  ⚠️  No observations to visualize")
        return
    
    # Plot 1: Discovered patterns per planet (using recent observations)
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    
    for planet in [0, 1, 2]:
        ax = axes[planet]
        period = PERIODS[planet]
        
        # Get all observations for this planet
        planet_obs = [o for o in observations if o['planet'] == planet]
        
        if not planet_obs:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center')
            continue
        
        # Group by position in cycle
        cycle_map = {}
        for obs in planet_obs:
            pos = obs['local_position']
            if pos not in cycle_map:
                cycle_map[pos] = []
            cycle_map[pos].append(obs['survived'])
        
        # Calculate success rate per position
        positions = sorted(cycle_map.keys())
        rates = [np.mean(cycle_map[pos]) for pos in positions]
        
        # Plot
        colors = ['#FF6B6B', '#4ECDC4', '#45B7D1']
        ax.bar(positions, rates, color=colors[planet], alpha=0.7, edgecolor='black')
        ax.set_xlabel('Position in Cycle')
        ax.set_ylabel('Survival Rate')
        ax.set_title(f'{PLANET_NAMES[planet]}\n(Period={period})')
        ax.set_ylim(0, 1.1)
        ax.grid(True, alpha=0.3)
        
        # Add average line
        avg_rate = np.mean([o['survived'] for o in planet_obs])
        ax.axhline(y=avg_rate, color='red', linestyle='--', linewidth=2, label=f'Average: {avg_rate:.1%}')
        ax.legend()
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/discovered_patterns.png", dpi=300, bbox_inches='tight')
    print(f"  ✓ Discovered patterns saved to {output_dir}/discovered_patterns.png")
    plt.close()
    
    # Plot 2: Observations over time (global perspective)
    fig, ax = plt.subplots(figsize=(14, 6))
    
    for planet in [0, 1, 2]:
        planet_obs = [o for o in observations if o['planet'] == planet]
        if not planet_obs:
            continue
        
        global_steps = [o['global_step'] for o in planet_obs]
        survivals = [o['survived'] for o in planet_obs]
        
        colors_map = {0: '#FF6B6B', 1: '#4ECDC4', 2: '#45B7D1'}
        ax.scatter(global_steps, survivals, color=colors_map[planet], s=100, alpha=0.6, 
                  label=PLANET_NAMES[planet], edgecolor='black')
    
    ax.set_xlabel('Global Step')
    ax.set_ylabel('Survival (0/1)')
    ax.set_title('Observations Over Time')
    ax.set_ylim(-0.1, 1.1)
    ax.grid(True, alpha=0.3)
    ax.legend()
    
    plt.tight_layout()
    plt.savefig(f"{output_dir}/observations_timeline.png", dpi=300, bbox_inches='tight')
    print(f"  ✓ Observations timeline saved to {output_dir}/observations_timeline.png")
    plt.close()
    
    # Plot 3: Execution log - decisions over time
    if strategy.execution_log:
        fig, ax = plt.subplots(figsize=(14, 6))
        
        execution_log = strategy.execution_log
        trips = [log['trip'] for log in execution_log]
        planets = [log['planet'] for log in execution_log]
        predictions = [log['predicted_rate'] for log in execution_log]
        actuals = [log['actual_survival'] for log in execution_log]
        
        # Color by planet
        colors_map = {0: '#FF6B6B', 1: '#4ECDC4', 2: '#45B7D1'}
        colors = [colors_map[p] for p in planets]
        
        # Scatter plot: predictions vs actuals
        ax.scatter(trips, predictions, color=colors, s=50, alpha=0.5, label='Predicted', marker='o')
        ax.scatter(trips, actuals, color=colors, s=50, alpha=0.8, label='Actual', marker='x', linewidths=2)
        
        # Cumulative success rate
        if len(actuals) > 0:
            cumulative_success = np.cumsum(actuals) / np.arange(1, len(actuals) + 1)
            ax.plot(trips, cumulative_success, color='green', linewidth=2.5, linestyle='--', label='Cumulative Success')
        
        ax.set_xlabel('Trip Number')
        ax.set_ylabel('Survival Rate')
        ax.set_title('Execution Phase: Predictions vs Actuals')
        ax.set_ylim(-0.1, 1.1)
        ax.grid(True, alpha=0.3)
        ax.legend(loc='best')
        
        plt.tight_layout()
        plt.savefig(f"{output_dir}/execution_predictions.png", dpi=300, bbox_inches='tight')
        print(f"  ✓ Execution predictions saved to {output_dir}/execution_predictions.png")
        plt.close()


class AdaptivePeriodicStrategy:
    """
    Adaptive Online Learning Strategy with Sliding Window.
    
    KEY INSIGHT: The system is dual-periodic and non-stationary!
    - Local periodicity: per-planet cycles (10, 20, 200)
    - Global drift: cycles shift as total steps increase
    
    Solution: Use RECENT observations only (sliding window).
    Don't trust calibration data - it becomes stale immediately.
    
    Strategy:
    1. Minimal calibration (30 Morties) - just get initial bearings
    2. Online learning during execution - continuously update model
    3. Sliding window (last 50 trips) - forget old, stale patterns
    4. Epsilon-greedy with decay - balance exploration and exploitation
    """
    
    def __init__(self, client: SphinxAPIClient):
        """Initialize strategy with API client."""
        self.client = client
        self.collector = DataCollector(client)
        
        # Per-planet tracking
        self.planet_usage = {0: 0, 1: 0, 2: 0}
        
        # ALL observations with full context (global timestamps!)
        # Format: {planet, local_position, global_step, survived}
        self.observations = []
        
        # Sliding window size for recent data only
        self.window_size = 50  # Use only last 50 observations
        
        # Tracking for logging
        self.execution_log = []
    
    def record_observation(self, planet: int, result: dict):
        """
        Record observation with FULL CONTEXT including global step.
        
        This is crucial for tracking drift over time!
        """
        self.observations.append({
            'planet': planet,
            'local_position': self.planet_usage[planet] % PERIODS[planet],
            'global_step': len(self.observations),
            'survived': 1.0 if result['survived'] else 0.0,
            'timestamp': len(self.observations)
        })
        self.planet_usage[planet] += result['morties_sent']
    
    def calibrate_planets(self, morties_per_trip: int = 1):
        """
        MINIMAL Calibration Phase.
        
        KEY CHANGE: Send MINIMAL Morties (just 10 per planet).
        Don't over-invest - calibration data becomes stale immediately due to drift!
        
        Better to use online learning during execution.
        
        - Planet 0: 10 Morties
        - Planet 1: 10 Morties
        - Planet 2: 10 Morties
        Total: 30 Morties (leaving 970 for execution)
        
        Args:
            morties_per_trip: Morties per trip (default 1 for max diversity)
        """
        print("\n" + "="*70)
        print("PHASE 1: MINIMAL CALIBRATION (Get Initial Bearings)")
        print("="*70)
        print(f"\nObjective: Quick snapshot of all planets (patterns will drift anyway)")
        print(f"Sending {morties_per_trip} Morty per trip")
        print(f"Total Morties for calibration: 30\n")
        
        # Minimal calibration per planet
        calibration_samples = 10  # Just 10 samples per planet
        
        for planet in [0, 1, 2]:
            planet_name = PLANET_NAMES[planet]
            period = PERIODS[planet]
            
            print(f"\nCalibrating {planet_name} (period={period})...")
            print(f"  Sending {calibration_samples} Morties ({calibration_samples} trips)")
            
            for trip in range(calibration_samples):
                try:
                    result = self.client.send_morties(planet, morties_per_trip)
                    self.record_observation(planet, result)
                    
                    if (trip + 1) % 5 == 0:
                        print(f"  Completed {trip + 1}/{calibration_samples} trips")
                
                except Exception as e:
                    print(f"  ⚠️  Error on trip {trip + 1}: {e}")
                    break
        
        # Analyze calibration results
        print("\n" + "-"*70)
        print("Calibration Summary:\n")
        
        for planet in [0, 1, 2]:
            period = PERIODS[planet]
            
            # Get observations for this planet from calibration phase
            planet_obs = [
                obs for obs in self.observations
                if obs['planet'] == planet
            ]
            
            if not planet_obs:
                print(f"{PLANET_NAMES[planet]}: No data collected\n")
                continue
            
            # Group by local position
            position_map = {}
            for obs in planet_obs:
                pos = obs['local_position']
                if pos not in position_map:
                    position_map[pos] = []
                position_map[pos].append(obs['survived'])
            
            # Calculate success rates
            position_rates = {
                pos: np.mean(survivals)
                for pos, survivals in position_map.items()
            }
            
            avg_rate = np.mean([obs['survived'] for obs in planet_obs])
            
            print(f"{PLANET_NAMES[planet]}:")
            print(f"  Calibration rate:     {avg_rate:.2%}")
            print(f"  Positions sampled:    {len(position_rates)} / {period}")
            print(f"  Observations:         {len(planet_obs)}")
            
            # Best/worst positions
            if position_rates:
                best_pos = max(position_rates, key=position_rates.get)
                worst_pos = min(position_rates, key=position_rates.get)
                best_rate = position_rates[best_pos]
                worst_rate = position_rates[worst_pos]
                print(f"  Best position:        {best_pos:3d} ({best_rate:.2%})")
                print(f"  Worst position:       {worst_pos:3d} ({worst_rate:.2%})")
                print(f"  Volatility:           {best_rate - worst_rate:.2%}")
            print()
    
    def predict_survival(self, planet: int, additional_morties: int = 3) -> float:
        """
        Predict survival using RECENT observations only (sliding window).
        
        KEY PRINCIPLE: Don't trust old data in non-stationary systems!
        Only use the last N observations to account for drift.
        
        Args:
            planet: Planet index
            additional_morties: Number of Morties to send (typically 3)
            
        Returns:
            Predicted survival rate (0.0 to 1.0)
        """
        period = PERIODS[planet]
        
        # Get RECENT observations only (last window_size trips)
        recent_obs = [
            obs for obs in self.observations[-self.window_size:]
            if obs['planet'] == planet
        ]
        
        if len(recent_obs) < 2:
            # Not enough data yet - return neutral prediction
            return 0.5
        
        # Calculate which local positions this batch will cover
        start_pos = self.planet_usage[planet] % period
        positions_covered = [
            (start_pos + i) % period
            for i in range(additional_morties)
        ]
        
        # Find recent observations at positions we'll cover
        survival_estimates = []
        
        for target_pos in positions_covered:
            # Find recent obs at this local position
            matching = [
                obs['survived'] for obs in recent_obs
                if obs['local_position'] == target_pos
            ]
            
            if matching:
                survival_estimates.append(np.mean(matching))
        
        # If we found observations for some positions, use their average
        if survival_estimates:
            return np.mean(survival_estimates)
        
        # Fallback: if no exact position matches, use nearby positions
        # (search ±15% of cycle)
        search_radius = max(1, int(period * 0.15))
        
        nearby = [
            obs['survived'] for obs in recent_obs
            if any(abs(obs['local_position'] - pos) <= search_radius 
                   for pos in positions_covered)
        ]
        
        if nearby:
            return np.mean(nearby)
        
        # Last resort: use overall average of recent observations
        return np.mean([obs['survived'] for obs in recent_obs])
    
    def select_best_planet(self, trip_number: int = 0) -> tuple:
        """
        Select planet with highest predicted survival using epsilon-greedy exploration.
        
        FIX #4: Add exploration to avoid getting stuck in suboptimal planets
        - Early phase: More exploration (higher epsilon)
        - Late phase: More exploitation (lower epsilon)
        - Ensures we discover all planets properly
        
        CRITICAL FIX: Convert numpy.int64 to native Python int for JSON serialization!
        
        Args:
            trip_number: Current trip number (for annealing epsilon)
            
        Returns:
            (planet_index: int, predicted_rate: float, all_predictions: dict)
        """
        # Set epsilon = 0 (no exploration)
        epsilon = 0.0
        
        # Explore: pick random planet
        if np.random.random() < epsilon:
            # FIX: Convert numpy.int64 to native Python int
            best_planet = int(np.random.choice([0, 1, 2]))
            predictions = {p: self.predict_survival(p, 3) for p in [0, 1, 2]}
            best_rate = predictions[best_planet]
            return best_planet, best_rate, predictions
        
        # Exploit: pick best predicted planet
        predictions = {}
        for planet in [0, 1, 2]:
            predictions[planet] = self.predict_survival(planet, additional_morties=3)
        
        best_planet = int(max(predictions, key=predictions.get))
        best_rate = predictions[best_planet]
        
        return best_planet, best_rate, predictions
    
    def execute_routing_phase(self, morties_available: int = 970, morties_per_trip: int = 3):
        """
        Phase 2: Execution with ONLINE LEARNING and SLIDING WINDOW.
        
        KEY CHANGES:
        1. Continuous learning - every trip updates the model
        2. Sliding window - forget old stale observations
        3. Higher exploration - 15-20% to track drift
        4. Adapt to non-stationarity automatically
        
        Args:
            morties_available: Number of Morties to route (after calibration)
            morties_per_trip: Morties per trip (default 3)
        """
        print("\n" + "="*70)
        print("PHASE 2: EXECUTION (Online Learning with Adaptation)")
        print("="*70)
        print(f"\nObjective: Route {morties_available} Morties with continuous learning")
        print(f"Strategy: Epsilon-greedy + sliding window (adapts to drift)\n")
        
        morties_remaining = morties_available
        trip_count = 0
        
        while morties_remaining > 0:
            batch_size = min(morties_per_trip, morties_remaining)
            
            # Select best planet
            best_planet, best_rate, all_predictions = self.select_best_planet(trip_count)
            
            # Sanity check
            assert isinstance(best_planet, int) and not isinstance(best_planet, np.integer), \
                f"Planet must be native Python int, got {type(best_planet)}"
            
            planet_name = PLANET_NAMES[best_planet]
            
            try:
                # Execute trip
                result = self.client.send_morties(best_planet, batch_size)
                
                # CRITICAL: Record observation with global context
                self.record_observation(best_planet, result)
                
                actual_survival = 1.0 if result['survived'] else 0.0
                morties_remaining -= batch_size
                trip_count += 1
                
                # Log execution
                self.execution_log.append({
                    'trip': trip_count,
                    'planet': best_planet,
                    'predicted_rate': best_rate,
                    'actual_survival': actual_survival,
                    'batch_size': batch_size,
                    'morties_remaining': morties_remaining,
                    'all_predictions': all_predictions,
                    'window_size': len(self.observations)
                })
                
                # Periodic reporting
                if trip_count % 50 == 0:
                    status = self.client.get_status()
                    recent_survival = [
                        obs['survived'] for obs in self.observations[-50:]
                    ]
                    recent_rate = np.mean(recent_survival) if recent_survival else 0
                    
                    print(f"Trip {trip_count}: {planet_name:25s} | "
                          f"Pred: {best_rate:.1%} | "
                          f"Actual: {actual_survival:.0%} | "
                          f"Recent avg: {recent_rate:.1%} | "
                          f"Saved: {status['morties_on_planet_jessica']} | "
                          f"Remaining: {morties_remaining}")
                    
                    # Show planet distribution
                    total_sent = sum(self.planet_usage.values())
                    if total_sent > 0:
                        print(f"        Distribution: ", end="")
                        for p in [0, 1, 2]:
                            pct = (self.planet_usage[p] / total_sent) * 100
                            print(f"P{p}={pct:5.1f}% ", end="")
                        print()
            
            except Exception as e:
                print(f"❌ Error on trip {trip_count + 1}: {e}")
                break
        
        print(f"\n✓ Routing complete ({trip_count} trips)")
    
    def generate_report(self):
        """Generate final report and statistics."""
        status = self.client.get_status()
        
        morties_saved = status['morties_on_planet_jessica']
        morties_lost = status['morties_lost']
        success_rate = (morties_saved / 1000) * 100
        
        print("\n" + "="*70)
        print("FINAL RESULTS")
        print("="*70)
        print(f"\n✓ Morties Saved:        {morties_saved:4d} / 1000")
        print(f"✗ Morties Lost:         {morties_lost:4d}")
        print(f"📍 Morties in Citadel:   {status['morties_in_citadel']:4d}")
        print(f"\n🎯 Success Rate:        {success_rate:6.2f}%")
        print(f"📊 Total Trips:         {len(self.execution_log):4d}")
        print(f"📝 Total Steps:         {status['steps_taken']:4d}")
        
        # Per-planet breakdown
        print(f"\nPer-Planet Usage:")
        for planet in [0, 1, 2]:
            print(f"  {PLANET_NAMES[planet]:25s}: {self.planet_usage[planet]:4d} Morties")
        
        # Prediction accuracy
        if self.execution_log:
            predictions = [log['predicted_rate'] for log in self.execution_log]
            actuals = [log['actual_survival'] for log in self.execution_log]
            
            mae = np.mean(np.abs(np.array(predictions) - np.array(actuals)))
            print(f"\nPrediction Quality:")
            print(f"  Mean Absolute Error: {mae:.3f}")
        
        print("\n" + "="*70)
        
        return {
            'morties_saved': morties_saved,
            'success_rate': success_rate,
            'total_trips': len(self.execution_log)
        }
    
    def save_execution_data(self, output_dir: str = "plots/PeriodicBanditStrategy"):
        """Save execution log and calibration data."""
        os.makedirs(output_dir, exist_ok=True)
        
        # Save execution log
        if self.execution_log:
            df_execution = pd.DataFrame(self.execution_log)
            df_execution.to_csv(f"{output_dir}/execution_log.csv", index=False)
            print(f"✓ Execution log saved to {output_dir}/execution_log.csv")
        
        # Save observation data (calibration + execution)
        if self.observations:
            df_obs = pd.DataFrame(self.observations)
            df_obs.to_csv(f"{output_dir}/all_observations.csv", index=False)
            print(f"✓ All observations saved to {output_dir}/all_observations.csv")
            
            # Save per-planet breakdown
            for planet in [0, 1, 2]:
                planet_obs = [obs for obs in self.observations if obs['planet'] == planet]
                if planet_obs:
                    df_planet = pd.DataFrame(planet_obs)
                    df_planet.to_csv(f"{output_dir}/observations_planet_{planet}.csv", index=False)


def main():
    """Main execution function."""
    print("="*70)
    print("MORTY EXPRESS CHALLENGE - PERIODIC BANDIT STRATEGY (Rule-Based)")
    print("="*70)
    print("\nExploiting deterministic periodic patterns in planet survival rates")
    print("Strategy: Map cycles directly, no curve fitting")
    print("Key insight: Pick the best PHASE of any planet, not the best planet\n")
    
    # Initialize
    print("[1/4] Initializing API client...")
    try:
        client = SphinxAPIClient()
        print("✓ API client initialized!\n")
    except ValueError as e:
        print(f"✗ Error: {e}")
        print("Please set up your API token first.")
        return
    
    # Start episode
    print("[2/4] Starting episode...")
    result = client.start_episode()
    print(f"✓ Episode started with {result['morties_in_citadel']} Morties\n")
    
    # Create strategy (now with online learning + sliding window)
    strategy = AdaptivePeriodicStrategy(client)
    
    # Phase 1: Minimal Calibration (only 30 Morties)
    print("[3/4] Minimal calibration phase...")
    strategy.calibrate_planets(morties_per_trip=1)
    
    # Calculate morties remaining
    total_calibration = sum(strategy.planet_usage.values())
    morties_available = 1000 - total_calibration
    
    print(f"\n✓ Calibration used {total_calibration} Morties")
    print(f"  Remaining for execution: {morties_available} Morties")
    print(f"  (Online learning will adapt to drift automatically)\n")
    
    # Phase 2: Execution with online learning
    print("[4/4] Execution phase (with online learning)...")
    strategy.execute_routing_phase(morties_available=morties_available, morties_per_trip=3)
    
    # Final report
    results = strategy.generate_report()
    
    # Save data
    print("\nSaving execution data...")
    strategy.save_execution_data()
    
    # Create custom visualizations for patterns
    print("Creating pattern visualizations...")
    create_pattern_visualizations(strategy, output_dir="plots/PeriodicBanditStrategy")
    print("✓ Pattern visualizations saved!")
    
    print("\n" + "="*70)
    print("✨ STRATEGY EXECUTION COMPLETE!")
    print("="*70)
    print(f"\n📊 Results Summary:")
    print(f"   Morties Saved: {results['morties_saved']} / 1000")
    print(f"   Success Rate: {results['success_rate']:.2f}%")
    print(f"   Trips Made: {results['total_trips']}")
    
    return results


if __name__ == "__main__":
    import sys
    
    print("\n🚀 Periodic Bandit Strategy - Morty Express Challenge\n")
    
    choice = input("Launch periodic bandit strategy? (yes/no): ").strip().lower()
    
    if choice in ['yes', 'y']:
        results = main()
    else:
        print("Goodbye! 👋")
        sys.exit(0)


import csv
import os

class ExperimentLogger:
    """
    Saves per-episode stats to a CSV file.
    """
    def __init__(self, reward_type: str, seed: int):
        self.reward_type = reward_type
        self.seed = seed
        self.filepath = f"results/{reward_type}_seed{seed}.csv"
        
        # Ensure directory exists
        os.makedirs(os.path.dirname(self.filepath), exist_ok=True)
        
        self.data = []
        self.fieldnames = ['episode', 'total_reward', 'ep_length', 'angle_variance', 'lyapunov_satisfaction_rate']

    def log_episode(self, ep: int, stats_dict: dict):
        """
        Records statistics for a single episode.
        """
        row = {
            'episode': ep,
            'total_reward': stats_dict.get('total_reward', 0.0),
            'ep_length': stats_dict.get('ep_length', 0),
            'angle_variance': stats_dict.get('angle_variance', 0.0),
            'lyapunov_satisfaction_rate': stats_dict.get('lyapunov_satisfaction_rate', 0.0)
        }
        self.data.append(row)
        
        if ep % 50 == 0:
            print(f"[{self.reward_type} | seed {self.seed}] Episode {ep:05d} | "
                  f"Reward: {row['total_reward']:8.2f} | "
                  f"Len: {row['ep_length']:4d} | "
                  f"Lyap Sat: {row['lyapunov_satisfaction_rate']:.3f}")

    def save(self):
        """
        Flushes all logged data to the CSV file.
        """
        with open(self.filepath, mode='w', newline='') as csvfile:
            csvfile.write("# underactuation_ratio=6\n")
            writer = csv.DictWriter(csvfile, fieldnames=self.fieldnames)
            writer.writeheader()
            for row in self.data:
                writer.writerow(row)

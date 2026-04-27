class Evaluator:
    """Computes metrics at any point during or after execution."""

    def __init__(self, env_wrapper):
        self._env_wrapper = env_wrapper

    def compute_q_score(self):
        """Compute q_score mirroring TaskMetric logic.

        Returns:
            float: q_score between 0.0 and 1.0
        """
        return self._env_wrapper._compute_q_score()

    def get_goal_status(self):
        """Get current goal predicate satisfaction status.

        Returns:
            dict: {"satisfied": [...], "unsatisfied": [...]}
        """
        return self._env_wrapper._get_goal_status()

    def is_task_complete(self):
        """Check if all goal conditions are satisfied.

        Returns:
            bool
        """
        done, _, _ = self._env_wrapper.check_goal()
        return done

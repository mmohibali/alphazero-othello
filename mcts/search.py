"""AlphaZero Monte Carlo Tree Search (MCTS) with PUCT, FPU, and Virtual-Loss Batching.

Sign Convention:
    Every `OthelloState` is canonical from `state.current_player`'s perspective,
    and every legal action (including `PASS_ACTION`) flips the active player.
    - `node.value_sum` accumulates backed-up outcomes from `node.state.current_player`'s
      perspective.
    - Therefore, when a parent node evaluates child `c`, the child's expected value
      from the parent's perspective is `-c.q_value`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Dict, List, Optional, Protocol, Tuple

import numpy as np

from engine.othello import ACTION_SPACE_SIZE, OthelloState


class BatchEvaluator(Protocol):
    """Minimal interface satisfied by AlphaZeroNet and lightweight test mocks."""

    def predict_batch(
        self, board_tensors: np.ndarray, legal_masks: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        ...


@dataclass(frozen=True)
class MCTSConfig:
    """Hyperparameters governing PUCT tree search."""

    num_simulations: int = 100
    c_puct: float = 1.5
    dirichlet_alpha: float = 0.3
    dirichlet_epsilon: float = 0.25
    fpu_reduction: float = 0.2
    batch_size: int = 8
    virtual_loss: float = 1.0


@dataclass
class SearchResult:
    """Full search output for both self-play training and GUI analysis telemetry."""

    best_action: int
    policy: np.ndarray              # shape (65,) float32 temperature-scaled visit probs
    visit_counts: np.ndarray        # shape (65,) int32 raw child visit counts
    q_values: np.ndarray            # shape (65,) float32 child Q-values from root player's view
    priors: np.ndarray              # shape (65,) float32 raw neural policy priors at root
    root_value: float               # root Q-value in [-1, 1] from root player's view
    principal_variation: List[int]  # greedy most-visited action sequence from root


class MCTSNode:
    """Single node inside the MCTS search tree."""

    __slots__ = (
        "state",
        "parent",
        "action",
        "raw_prior",
        "prior",
        "visit_count",
        "value_sum",
        "children",
        "is_expanded",
        "is_terminal",
        "terminal_val",
    )

    def __init__(
        self,
        state: OthelloState,
        parent: Optional[MCTSNode] = None,
        action: Optional[int] = None,
        prior: float = 1.0,
    ) -> None:
        self.state = state
        self.parent = parent
        self.action = action
        self.raw_prior = float(prior)
        self.prior = float(prior)
        self.visit_count: int = 0
        self.value_sum: float = 0.0
        self.children: Dict[int, MCTSNode] = {}
        self.is_expanded: bool = False
        self.is_terminal: bool = state.is_terminal()
        self.terminal_val: float = state.terminal_value() if self.is_terminal else 0.0

    @property
    def q_value(self) -> float:
        """Mean backed-up value from this node's active player perspective."""
        if self.visit_count == 0:
            return 0.0
        return self.value_sum / self.visit_count

    def expand(self, priors: np.ndarray) -> None:
        """Populate legal child nodes using masked policy priors."""
        if self.is_expanded or self.is_terminal:
            return
        for action in self.state.legal_actions():
            child_state = self.state.apply_action(action)
            self.children[action] = MCTSNode(
                state=child_state,
                parent=self,
                action=action,
                prior=float(priors[action]),
            )
        self.is_expanded = True


def visit_counts_to_policy(
    visit_counts: np.ndarray,
    temperature: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Convert raw visit counts into an action probability distribution.

    - temperature <= 1e-3: greedy one-hot on max-visit action (random tie-breaking).
    - temperature > 0: numerically stable softmax over log(visits) / temperature.
    """
    policy = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
    nonzero_indices = np.flatnonzero(visit_counts > 0)
    if len(nonzero_indices) == 0:
        raise ValueError("Cannot build policy from all-zero visit counts.")

    if temperature <= 1e-3:
        max_visits = visit_counts[nonzero_indices].max()
        best_candidates = nonzero_indices[visit_counts[nonzero_indices] == max_visits]
        chosen = int(rng.choice(best_candidates))
        policy[chosen] = 1.0
        return policy

    if abs(temperature - 1.0) < 1e-6:
        total = float(visit_counts[nonzero_indices].sum())
        policy[nonzero_indices] = visit_counts[nonzero_indices] / total
        return policy

    # Log-space scaling prevents float overflow/underflow at low temperatures
    log_counts = np.log(visit_counts[nonzero_indices].astype(np.float64)) / temperature
    log_counts -= np.max(log_counts)
    weights = np.exp(log_counts)
    policy[nonzero_indices] = (weights / np.sum(weights)).astype(np.float32)
    return policy


class MCTS:
    """Neural-guided PUCT Monte Carlo Tree Search engine with tree reuse."""

    def __init__(
        self,
        evaluator: BatchEvaluator,
        config: Optional[MCTSConfig] = None,
        seed: Optional[int] = None,
    ) -> None:
        self.evaluator = evaluator
        self.config = config or MCTSConfig()
        self.rng = np.random.default_rng(seed)
        self.root: Optional[MCTSNode] = None

    def reset(self) -> None:
        """Clear the retained search tree."""
        self.root = None

    def advance_root(self, action: int) -> None:
        """Step the retained search tree forward after `action` is played."""
        if self.root is None:
            return
        if action in self.root.children:
            new_root = self.root.children[action]
            new_root.parent = None
            self.root = new_root
        else:
            self.root = None

    def _select_child(self, node: MCTSNode, is_root: bool) -> MCTSNode:
        """Choose the child maximizing PUCT with First Play Urgency (FPU)."""
        sqrt_parent = math.sqrt(max(1, node.visit_count))
        c_puct = self.config.c_puct

        # At the root, keep neutral FPU (0.0) so Dirichlet exploration works cleanly.
        # Deeper in the tree, discount unvisited moves relative to parent Q.
        if is_root or node.visit_count == 0:
            fpu_value = 0.0
        else:
            fpu_value = max(-1.0, min(1.0, node.q_value - self.config.fpu_reduction))

        best_score = -float("inf")
        best_child: Optional[MCTSNode] = None

        for child in node.children.values():
            q_from_parent = -child.q_value if child.visit_count > 0 else fpu_value
            u_score = c_puct * child.prior * sqrt_parent / (1 + child.visit_count)
            score = q_from_parent + u_score
            if score > best_score:
                best_score = score
                best_child = child

        assert best_child is not None
        return best_child

    def _apply_root_noise(self, root: MCTSNode) -> None:
        """Blend Dirichlet noise into root child priors without mutating `raw_prior`."""
        actions = list(root.children.keys())
        if not actions:
            return
        noise = self.rng.dirichlet([self.config.dirichlet_alpha] * len(actions))
        eps = self.config.dirichlet_epsilon
        for action, n_val in zip(actions, noise):
            child = root.children[action]
            child.prior = (1.0 - eps) * child.raw_prior + eps * float(n_val)

    @staticmethod
    def _restore_root_priors(root: MCTSNode) -> None:
        """Restore un-noised `raw_prior` values on root children."""
        for child in root.children.values():
            child.prior = child.raw_prior

    def _apply_virtual_loss(self, path: List[MCTSNode]) -> None:
        """Temporarily penalize a selected path so concurrent batch paths diversify."""
        vl = self.config.virtual_loss
        # Root only gets a visit bump so sibling U-terms reflect pending work
        path[0].visit_count += 1
        for node in path[1:]:
            node.visit_count += 1
            # Increasing node.value_sum makes -node.q_value worse for its parent
            node.value_sum += vl

    def _revert_virtual_loss(self, path: List[MCTSNode]) -> None:
        """Undo virtual loss applied along `path`."""
        vl = self.config.virtual_loss
        path[0].visit_count -= 1
        for node in path[1:]:
            node.visit_count -= 1
            node.value_sum -= vl

    @staticmethod
    def _backpropagate(path: List[MCTSNode], leaf_value: float) -> None:
        """Propagate `leaf_value` (from leaf player's view) up to the root."""
        value = leaf_value
        for node in reversed(path):
            node.visit_count += 1
            node.value_sum += value
            value = -value

    @staticmethod
    def _extract_pv(root: MCTSNode, max_depth: int = 8) -> List[int]:
        """Follow the highest-visited child chain to form the Principal Variation."""
        pv: List[int] = []
        node = root
        for _ in range(max_depth):
            if not node.children:
                break
            best_action, best_child = max(
                node.children.items(),
                key=lambda item: (item[1].visit_count, -item[1].q_value),
            )
            if best_child.visit_count == 0:
                break
            pv.append(best_action)
            node = best_child
        return pv

    def _ensure_root(self, state: OthelloState) -> MCTSNode:
        """Reuse retained root if it matches `state`, otherwise create and expand a fresh root."""
        if state.is_terminal():
            raise ValueError("Cannot run MCTS on a terminal game state.")

        if self.root is None or self.root.state != state:
            self.root = MCTSNode(state=state)

        if not self.root.is_expanded:
            tensors = state.to_tensor()[np.newaxis, ...]
            masks = state.legal_action_mask()[np.newaxis, ...]
            priors_batch, values_batch = self.evaluator.predict_batch(tensors, masks)
            self.root.expand(priors_batch[0])
            self.root.visit_count += 1
            self.root.value_sum += float(values_batch[0])

        return self.root

    def search(
        self,
        state: OthelloState,
        temperature: float = 1.0,
        add_noise: bool = False,
        num_simulations: Optional[int] = None,
    ) -> SearchResult:
        """Run PUCT MCTS from `state` and return move choice plus full analysis telemetry."""
        root = self._ensure_root(state)

        if add_noise:
            self._apply_root_noise(root)
        else:
            self._restore_root_priors(root)

        total_sims = (
            self.config.num_simulations if num_simulations is None else num_simulations
        )
        batch_size = max(1, self.config.batch_size)
        remaining = total_sims

        while remaining > 0:
            current_batch = min(batch_size, remaining)
            remaining -= current_batch

            terminal_paths: List[Tuple[List[MCTSNode], float]] = []
            leaf_paths: List[Tuple[List[MCTSNode], MCTSNode]] = []
            unique_leaves: Dict[int, MCTSNode] = {}

            # 1. Select `current_batch` paths with virtual loss for batch diversity
            for _ in range(current_batch):
                node = root
                path = [node]
                while node.is_expanded and not node.is_terminal:
                    node = self._select_child(node, is_root=(node is root))
                    path.append(node)

                if current_batch > 1:
                    self._apply_virtual_loss(path)

                if node.is_terminal:
                    terminal_paths.append((path, node.terminal_val))
                else:
                    leaf_paths.append((path, node))
                    unique_leaves[id(node)] = node

            # 2. Evaluate all unique unexpanded leaves in a single batched neural call
            eval_results: Dict[int, float] = {}
            if unique_leaves:
                leaf_list = list(unique_leaves.values())
                tensors = np.stack([lf.state.to_tensor() for lf in leaf_list], axis=0)
                masks = np.stack([lf.state.legal_action_mask() for lf in leaf_list], axis=0)
                priors_batch, values_batch = self.evaluator.predict_batch(tensors, masks)

                for lf, priors, val in zip(leaf_list, priors_batch, values_batch):
                    lf.expand(priors)
                    eval_results[id(lf)] = float(val)

            # 3. Revert virtual loss and backpropagate exact values
            for path, term_val in terminal_paths:
                if current_batch > 1:
                    self._revert_virtual_loss(path)
                self._backpropagate(path, term_val)

            for path, leaf in leaf_paths:
                if current_batch > 1:
                    self._revert_virtual_loss(path)
                self._backpropagate(path, eval_results[id(leaf)])

        # 4. Collect root statistics for training targets & GUI heatmap
        visit_counts = np.zeros(ACTION_SPACE_SIZE, dtype=np.int32)
        q_values = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)
        priors = np.zeros(ACTION_SPACE_SIZE, dtype=np.float32)

        for action, child in root.children.items():
            visit_counts[action] = child.visit_count
            q_values[action] = -child.q_value if child.visit_count > 0 else 0.0
            priors[action] = child.raw_prior

        policy = visit_counts_to_policy(visit_counts, temperature=temperature, rng=self.rng)
        if temperature <= 1e-3:
            best_action = int(np.argmax(policy))
        else:
            best_action = int(self.rng.choice(ACTION_SPACE_SIZE, p=policy))

        return SearchResult(
            best_action=best_action,
            policy=policy,
            visit_counts=visit_counts,
            q_values=q_values,
            priors=priors,
            root_value=root.q_value,
            principal_variation=self._extract_pv(root),
        )
"""
simulation.py
=============
시간에 따른 DNA 구조 변화를 계산하는 모듈. 에너지 함수로부터 힘을 계산하고,
수용액 속 열적 흔들림을 나타내는 무작위 힘을 더하여 접힘 과정을 진행시킨다.

담당: 김세윤 (24023)
관련 함수: compute_force, step, run_simulation

적분기: 과감쇠(overdamped) Langevin = Brownian dynamics.
    x(t+dt) = x(t) + (D/kT) F(x) dt + sqrt(2 D dt) ξ,   ξ ~ N(0, I)
과감쇠 동역학은 관성을 무시하므로 안정적이며 코어스-그레인 접힘 모사에 적합하다.

UmbrellaSampler: 집단 변수 Q 에 조화 편향을 걸어 접힘/펼침 중간 상태를 강제로
샘플링한다 (WHAM 입력 생성).
"""

from __future__ import annotations
import numpy as np

from chain import BeadChain
from energy import EnergyFunction
from analysis import NativeContactQ, calc_q_score, count_native_pairs


class HarmonicBias:
    """집단 변수 Q 에 대한 조화 편향:  V = 0.5 k (Q - Q0)^2."""

    def __init__(self, cv: NativeContactQ, q_center: float, k_bias: float) -> None:
        self.cv = cv
        self.q0 = q_center
        self.k = k_bias

    def energy(self, positions: np.ndarray) -> float:
        q = self.cv.value(positions)
        return 0.5 * self.k * (q - self.q0) ** 2

    def force(self, positions: np.ndarray) -> np.ndarray:
        q = self.cv.value(positions)
        # F = -dV/dx = -k (Q - Q0) dQ/dx
        return -self.k * (q - self.q0) * self.cv.gradient(positions)


class LangevinSimulator:
    """과감쇠 Langevin(Brownian) 동역학 적분기."""

    def __init__(self, chain: BeadChain, energy_fn: EnergyFunction, *,
                 temperature: float = 1.0, dt: float = 0.002,
                 diffusion: float = 1.0,
                 bias: HarmonicBias | None = None,
                 force_cap: float = 50.0,
                 rng: np.random.Generator | None = None) -> None:
        self.chain = chain
        self.energy_fn = energy_fn
        self.kT = temperature
        self.dt = dt
        self.D = diffusion
        self.bias = bias
        self.force_cap = force_cap
        self.rng = rng if rng is not None else np.random.default_rng()

    # 김세윤 담당 핵심 함수 -------------------------------------------------
    def compute_force(self) -> np.ndarray:
        """포텐셜 힘 + (있다면) 편향 힘을 합산하여 반환한다. 큰 힘은 제한한다."""
        f = self.energy_fn.compute_total_force(self.chain.positions)
        if self.bias is not None:
            f += self.bias.force(self.chain.positions)
        # 비드별 힘 크기를 force_cap 으로 제한하여 수치 발산을 방지한다.
        mag = np.linalg.norm(f, axis=1, keepdims=True)
        scale = np.where(mag > self.force_cap, self.force_cap / mag, 1.0)
        return f * scale

    def minimize(self, n_steps: int = 500, step_size: float = 1e-3) -> None:
        """경사 하강(steepest descent)으로 초기 구조의 큰 힘을 완화한다."""
        for _ in range(n_steps):
            f = self.compute_force()
            self.chain.positions = self.chain.positions + step_size * f
            self.chain.positions[0] = self.chain.positions[0]

    def step(self) -> None:
        """과감쇠 Langevin 한 스텝: 결정론적 변위 + 열적 무작위 변위."""
        f = self.compute_force()
        pos = self.chain.positions
        noise = self.rng.normal(0.0, 1.0, pos.shape)
        drift = (self.D / self.kT) * f * self.dt
        random = np.sqrt(2.0 * self.D * self.dt) * noise
        new_pos = pos + drift + random
        new_pos[0] = pos[0]                 # 첫 비드를 고정하여 전체 표류 제거
        self.chain.positions = new_pos

    def run_simulation(self, n_steps: int, save_interval: int = 50,
                       record_energy: bool = True) -> dict:
        """시뮬레이션을 실행하고 궤적·Q·에너지·염기쌍 수를 기록한다."""
        native = self.chain.dna.native_pairs
        traj, q_trace, e_trace, npair_trace = [], [], [], []
        for s in range(n_steps):
            self.step()
            if s % save_interval == 0:
                p = self.chain.positions.copy()
                traj.append(p)
                q_trace.append(calc_q_score(p, native))
                npair_trace.append(count_native_pairs(p, native))
                if record_energy:
                    e_trace.append(self.energy_fn.calc_total_energy(p))
        return {
            "trajectory": traj,
            "q": np.array(q_trace),
            "energy": np.array(e_trace),
            "n_pairs": np.array(npair_trace),
            "save_interval": save_interval,
        }


class UmbrellaSampler:
    """Q 축을 여러 창(window)으로 나누어 각 창에서 편향 시뮬레이션을 수행한다."""

    def __init__(self, dna, energy_fn: EnergyFunction, *,
                 n_windows: int = 10, k_bias: float = 80.0,
                 temperature: float = 1.0, dt: float = 0.002,
                 cv_rc: float = 1.5, cv_beta: float = 6.0,
                 seed_temperature: float = 0.9,
                 rng: np.random.Generator | None = None) -> None:
        self.dna = dna
        self.energy_fn = energy_fn
        self.n_windows = n_windows
        self.k_bias = k_bias
        self.kT = temperature
        self.dt = dt
        self.seed_T = seed_temperature
        self.cv = NativeContactQ(dna.native_pairs, r_c=cv_rc, beta=cv_beta)
        self.centers = np.linspace(0.05, 0.95, n_windows)
        self.rng = rng if rng is not None else np.random.default_rng()

    def _make_seeds(self, n_steps: int, save_interval: int) -> tuple[list, np.ndarray]:
        """접힘(낮은 온도) 궤적을 돌려 Q 전 구간의 씨앗 구조를 모은다.

        접촉 CV 의 기울기는 r≈r_c 부근에서만 유효하므로(접촉이 끊긴 펼친 구조에서는
        기울기가 0 에 가까워 편향이 작동하지 않는다), 각 창을 목표 Q 에 가까운 실제
        구조에서 출발시켜야 한다. 접힘 온도에서 궤적은 Q=0→1 을 훑고 지나가므로
        전 구간의 씨앗을 얻을 수 있다 (표준 umbrella 창 seeding 기법).
        """
        chain = BeadChain(self.dna, rng=self.rng)
        chain.create_initial_chain(mode="random", jitter=0.6)
        sim = LangevinSimulator(chain, self.energy_fn, temperature=self.seed_T,
                                dt=self.dt, rng=self.rng)
        sim.minimize(n_steps=300)
        frames, qs = [], []
        for s in range(n_steps):
            sim.step()
            if s % save_interval == 0:
                p = chain.positions.copy()
                frames.append(p)
                qs.append(self.cv.value(p))
        return frames, np.array(qs)

    def run(self, steps_per_window: int = 4000, equil: int = 1000,
            save_interval: int = 10, seed_steps: int = 40000,
            seed_interval: int = 50) -> dict:
        """각 창에서 편향 시뮬레이션을 돌려 CV 표본을 모은다 (WHAM 입력).

        먼저 편향 없는 궤적으로 씨앗 구조를 만든 뒤, 각 창을 목표 Q 에 가장 가까운
        씨앗에서 출발시킨다.
        """
        seed_frames, seed_qs = self._make_seeds(seed_steps, seed_interval)

        samples: list[np.ndarray] = []
        for w, q0 in enumerate(self.centers):
            # 목표 Q0 에 가장 가까운 씨앗 구조 선택
            idx = int(np.argmin(np.abs(seed_qs - q0)))
            chain = BeadChain(self.dna, rng=self.rng)
            chain.create_initial_chain(mode="random", jitter=0.6)
            chain.positions = seed_frames[idx].copy()
            bias = HarmonicBias(self.cv, q0, self.k_bias)
            sim = LangevinSimulator(chain, self.energy_fn, temperature=self.kT,
                                    dt=self.dt, bias=bias, rng=self.rng)
            cv_vals = []
            for s in range(steps_per_window):
                sim.step()
                if s >= equil and s % save_interval == 0:
                    cv_vals.append(self.cv.value(chain.positions))
            samples.append(np.array(cv_vals))
        return {
            "samples": samples,
            "centers": list(self.centers),
            "k_bias": [self.k_bias] * self.n_windows,
        }


if __name__ == "__main__":
    from sequence import benchmark_sequences
    dna = benchmark_sequences()["A"]
    rng = np.random.default_rng(42)
    chain = BeadChain(dna, rng=rng)
    chain.create_initial_chain("extended")
    ef = EnergyFunction(dna, k_bond=100.0, eps_pair=6.0)
    sim = LangevinSimulator(chain, ef, temperature=1.0, dt=0.001, rng=rng)
    sim.minimize(300, step_size=1e-3)
    out = sim.run_simulation(40000, save_interval=200)
    print(f"Q 시작={out['q'][0]:.2f}  Q 끝(평균 마지막10)={out['q'][-10:].mean():.2f}  "
          f"최대 Q={out['q'].max():.2f}")
    print(f"에너지 시작={out['energy'][0]:.1f}  에너지 끝={out['energy'][-1]:.1f}")

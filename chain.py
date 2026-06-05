"""
chain.py
========
DNA 서열을 코어스-그레인 비드(bead) 사슬 구조로 변환하고, 각 비드의 위치와
연결 관계를 관리하는 모듈. 또한 Worm-Like Chain(WLC) Monte Carlo 모델을 포함한다.

담당: 장민서 (24091)
관련 함수: create_initial_chain, check_overlap, get_distance

코어스-그레인 가정: 뉴클레오타이드 하나를 하나의 비드로 본다.
인접 비드는 결합 길이 b0 만큼 떨어져 있고, 사슬은 굽힘 강성(WLC)을 가진다.
"""

from __future__ import annotations
import numpy as np

from sequence import DNASequence


class BeadChain:
    """DNA 서열에 대응하는 비드 사슬의 좌표/구조 정보를 관리하는 클래스."""

    def __init__(self, dna: DNASequence, bond_length: float = 1.0, dim: int = 3,
                 rng: np.random.Generator | None = None) -> None:
        self.dna = dna
        self.n_beads = dna.length
        self.bond_length = bond_length          # 결합 평형 길이 b0
        self.dim = dim
        self.rng = rng if rng is not None else np.random.default_rng()
        # 좌표 배열: (N, dim)
        self.positions = np.zeros((self.n_beads, dim), dtype=float)

    # ------------------------------------------------------------------
    # 장민서 담당 핵심 함수
    # ------------------------------------------------------------------
    def create_initial_chain(self, mode: str = "extended",
                             jitter: float = 0.15) -> np.ndarray:
        """초기 비드 사슬 구조를 생성한다.

        mode = "extended" : 거의 펼쳐진(직선) 사슬에서 출발 (접힘 관찰용)
        mode = "random"   : Worm-Like Chain 방식으로 무작위 굽힘을 준 사슬
        jitter            : extended 모드에서 약간의 열적 흔들림 진폭
        """
        if mode == "extended":
            # 결합 길이를 정확히 b0 로 유지하면서 +x 방향으로 거의 직선인 사슬을
            # 만든다. 방향에만 작은 잡음을 주므로 초기 결합 스트레스가 없다.
            pos = np.zeros((self.n_beads, self.dim))
            direction = np.zeros(self.dim); direction[0] = 1.0
            for i in range(1, self.n_beads):
                noise = self.rng.normal(0.0, jitter, self.dim)
                direction = direction + noise
                direction /= np.linalg.norm(direction)
                pos[i] = pos[i - 1] + self.bond_length * direction
        elif mode == "random":
            pos = self._random_walk_chain(persistence=2.0)
        else:
            raise ValueError(f"알 수 없는 초기화 모드: {mode!r}")
        self.positions = pos
        return self.positions

    def get_distance(self, i: int, j: int) -> float:
        """비드 i 와 j 사이의 유클리드 거리를 반환한다."""
        return float(np.linalg.norm(self.positions[i] - self.positions[j]))

    def check_overlap(self, min_dist: float = 0.8) -> bool:
        """비결합 비드 쌍 중 min_dist 보다 가까운 겹침이 있으면 True 를 반환한다."""
        for i in range(self.n_beads):
            for j in range(i + 2, self.n_beads):   # 인접(결합) 쌍은 제외
                if self.get_distance(i, j) < min_dist:
                    return True
        return False

    # ------------------------------------------------------------------
    # 보조 기능
    # ------------------------------------------------------------------
    def distance_matrix(self) -> np.ndarray:
        """모든 비드 쌍 간 거리 행렬 (N, N) 을 반환한다."""
        diff = self.positions[:, None, :] - self.positions[None, :, :]
        return np.linalg.norm(diff, axis=-1)

    def end_to_end_distance(self) -> float:
        return self.get_distance(0, self.n_beads - 1)

    def radius_of_gyration(self) -> float:
        center = self.positions.mean(axis=0)
        return float(np.sqrt(((self.positions - center) ** 2).sum(axis=1).mean()))

    def _random_walk_chain(self, persistence: float) -> np.ndarray:
        """굽힘 강성을 가진 무작위 사슬(WLC 근사)을 생성한다."""
        pos = np.zeros((self.n_beads, self.dim))
        direction = np.array([1.0, 0.0, 0.0][: self.dim])
        for i in range(1, self.n_beads):
            noise = self.rng.normal(0.0, 1.0 / persistence, self.dim)
            direction = direction + noise
            direction /= np.linalg.norm(direction)
            pos[i] = pos[i - 1] + self.bond_length * direction
        return pos

    def copy(self) -> "BeadChain":
        new = BeadChain(self.dna, self.bond_length, self.dim, self.rng)
        new.positions = self.positions.copy()
        return new


class WLCModel:
    """Worm-Like Chain 모델의 Monte Carlo 샘플러.

    굽힘 강성을 가진 사슬을 다수 생성하여 지속 길이(persistence length)와
    end-to-end 거리 분포를 검증하는 데 사용한다 (계획서 2단계 산출물).

    WLC 이론: 자유 사슬의 평균 제곱 end-to-end 거리는
        <R^2> = 2 L_p L [1 - (L_p / L)(1 - exp(-L / L_p))]
    여기서 L 은 윤곽 길이, L_p 는 지속 길이.
    """

    def __init__(self, n_beads: int, bond_length: float = 1.0,
                 persistence_length: float = 3.0,
                 rng: np.random.Generator | None = None) -> None:
        self.n_beads = n_beads
        self.bond_length = bond_length
        self.lp = persistence_length
        self.rng = rng if rng is not None else np.random.default_rng()

    def sample_conformation(self) -> np.ndarray:
        """굽힘 강성 kappa = Lp/b0 를 갖는 사슬 하나를 샘플링한다 (3D 자유 회전)."""
        kappa = self.lp / self.bond_length
        pos = np.zeros((self.n_beads, 3))
        t = np.array([1.0, 0.0, 0.0])      # 첫 결합 방향(tangent)
        for i in range(1, self.n_beads):
            # Kratky-Porod 굽힘: P(cosθ) ∝ exp(kappa·cosθ), cosθ∈[-1,1]
            # 역CDF 샘플링: cosθ = (1/kappa)·ln(e^-kappa + U·(e^kappa - e^-kappa))
            u = self.rng.uniform(0.0, 1.0)
            cos_theta = (1.0 / kappa) * np.log(
                np.exp(-kappa) + u * (np.exp(kappa) - np.exp(-kappa))
            )
            cos_theta = np.clip(cos_theta, -1.0, 1.0)
            theta = np.arccos(cos_theta)
            phi = self.rng.uniform(0, 2 * np.pi)
            t = self._rotate_tangent(t, theta, phi)
            pos[i] = pos[i - 1] + self.bond_length * t
        return pos

    @staticmethod
    def _rotate_tangent(t: np.ndarray, theta: float, phi: float) -> np.ndarray:
        """현재 tangent t 를 극각 theta, 방위각 phi 만큼 회전한다."""
        # t 에 수직인 임의의 정규직교 기저 (e1, e2) 구성
        a = np.array([1.0, 0.0, 0.0]) if abs(t[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(t, a); e1 /= np.linalg.norm(e1)
        e2 = np.cross(t, e1)
        new_t = (np.cos(theta) * t
                 + np.sin(theta) * (np.cos(phi) * e1 + np.sin(phi) * e2))
        return new_t / np.linalg.norm(new_t)

    def sample_ensemble(self, n_samples: int = 2000) -> dict[str, np.ndarray]:
        """다수 구조를 샘플링하여 end-to-end 거리 분포와 측정 Lp 를 반환한다."""
        r_ee = np.empty(n_samples)
        # tangent 상관으로부터 지속 길이 측정: <t_i . t_{i+s}> = exp(-s b / Lp)
        max_sep = self.n_beads - 1
        corr = np.zeros(max_sep)
        counts = np.zeros(max_sep)
        for k in range(n_samples):
            pos = self.sample_conformation()
            r_ee[k] = np.linalg.norm(pos[-1] - pos[0])
            tangents = np.diff(pos, axis=0)
            tangents /= np.linalg.norm(tangents, axis=1, keepdims=True)
            for s in range(1, len(tangents)):
                dots = np.sum(tangents[:-s] * tangents[s:], axis=1)
                corr[s] += dots.sum()
                counts[s] += len(dots)
        with np.errstate(divide="ignore", invalid="ignore"):
            corr = np.where(counts > 0, corr / counts, np.nan)
        return {"r_ee": r_ee, "tangent_corr": corr}

    def theoretical_r2(self) -> float:
        """WLC 이론값 <R^2> 를 반환한다."""
        L = (self.n_beads - 1) * self.bond_length
        lp = self.lp
        return 2 * lp * L * (1 - (lp / L) * (1 - np.exp(-L / lp)))


if __name__ == "__main__":
    from sequence import benchmark_sequences
    dna = benchmark_sequences()["A"]
    chain = BeadChain(dna, bond_length=1.0, dim=3,
                      rng=np.random.default_rng(0))
    chain.create_initial_chain("extended")
    print("초기 end-to-end 거리:", round(chain.end_to_end_distance(), 3))
    print("겹침 존재 여부:", chain.check_overlap(0.8))
    print("거리 (0, 11):", round(chain.get_distance(0, 11), 3))

    wlc = WLCModel(n_beads=20, bond_length=1.0, persistence_length=3.0,
                   rng=np.random.default_rng(0))
    res = wlc.sample_ensemble(1000)
    print("WLC 측정 <R^2>:", round((res["r_ee"] ** 2).mean(), 2),
          " 이론값:", round(wlc.theoretical_r2(), 2))

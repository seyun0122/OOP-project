"""
energy.py
=========
접힘 구조의 안정성을 평가하는 코어스-그레인 포텐셜 에너지 계산 모듈.

담당: 김세윤 (24023)
관련 함수: calc_bond_energy, calc_angle_energy, calc_pairing_energy, calc_total_energy

설계: 각 상호작용을 Potential 추상 클래스의 하위 클래스로 분리하여 조합(composition)
한다. 모든 포텐셜은 energy(에너지)와 force(해석적 힘=음의 기울기)를 함께 제공하므로
Langevin 적분기가 동일한 인터페이스로 힘을 모을 수 있다.

구조 기반(Go-like) 모델을 사용한다:
  - 결합  : 인접 비드의 조화(harmonic) 결합
  - 굽힘  : Kratky-Porod 굽힘 강성  k_angle (1 - cos θ)
  - 염기쌍: native pair 에만 작용하는 10-12 인력 우물 (수소결합/적층의 단순화)
  - 배제부피: 비결합·비native 쌍의 WCA 반발 (비드 겹침 방지)
  - 정전기: Debye-Huckel 차폐 쿨롱 (염 농도 의존, 선택적)
모든 에너지는 kT 단위로 둔다.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
import numpy as np

from sequence import DNASequence


class Potential(ABC):
    """모든 상호작용 항의 공통 인터페이스."""

    name = "potential"

    @abstractmethod
    def energy(self, positions: np.ndarray) -> float:
        ...

    @abstractmethod
    def force(self, positions: np.ndarray) -> np.ndarray:
        """각 비드에 작용하는 힘 F = -∇E 를 (N, dim) 배열로 반환한다."""
        ...


class BondPotential(Potential):
    """인접 비드 사이의 조화 결합:  E = Σ k (r - b0)^2."""

    name = "bond"

    def __init__(self, k_bond: float = 200.0, b0: float = 1.0) -> None:
        self.k = k_bond
        self.b0 = b0

    def energy(self, positions: np.ndarray) -> float:
        d = np.diff(positions, axis=0)
        r = np.linalg.norm(d, axis=1)
        return float(self.k * np.sum((r - self.b0) ** 2))

    def force(self, positions: np.ndarray) -> np.ndarray:
        f = np.zeros_like(positions)
        d = np.diff(positions, axis=0)              # r_{i+1}-r_i
        r = np.linalg.norm(d, axis=1)
        r_safe = np.where(r > 1e-12, r, 1e-12)
        dEdr = 2 * self.k * (r - self.b0)           # dE/dr
        rhat = d / r_safe[:, None]
        fmag = (dEdr / 1.0)[:, None] * rhat         # dE/dpos_{i+1}
        f[1:] -= fmag                               # F_{i+1} = -dE/dpos_{i+1}
        f[:-1] += fmag                              # F_i     = +dE/dpos_{i+1}
        return f


class AnglePotential(Potential):
    """Kratky-Porod 굽힘 강성:  E = Σ k_angle (1 - cos θ_i)."""

    name = "angle"

    def __init__(self, k_angle: float = 2.0) -> None:
        self.k = k_angle

    def energy(self, positions: np.ndarray) -> float:
        if len(positions) < 3:
            return 0.0
        u = positions[1:-1] - positions[:-2]        # 이전 결합 벡터
        v = positions[2:] - positions[1:-1]         # 다음 결합 벡터
        un = u / np.linalg.norm(u, axis=1, keepdims=True)
        vn = v / np.linalg.norm(v, axis=1, keepdims=True)
        cos_t = np.sum(un * vn, axis=1)
        return float(self.k * np.sum(1.0 - cos_t))

    def force(self, positions: np.ndarray) -> np.ndarray:
        """Kratky-Porod 굽힘의 해석적 힘.  F = k·∂cosθ/∂x  (E=k(1-cosθ))."""
        f = np.zeros_like(positions)
        n = len(positions)
        if n < 3:
            return f
        for i in range(1, n - 1):
            u = positions[i] - positions[i - 1]
            v = positions[i + 1] - positions[i]
            lu = np.linalg.norm(u); lv = np.linalg.norm(v)
            if lu < 1e-9 or lv < 1e-9:
                continue
            cos_t = np.dot(u, v) / (lu * lv)
            a = v / (lu * lv) - cos_t * u / lu**2     # ∂cosθ/∂u
            b = u / (lu * lv) - cos_t * v / lv**2     # ∂cosθ/∂v
            f[i - 1] += -self.k * a
            f[i + 1] += self.k * b
            f[i] += self.k * (a - b)
        return f


class PairingPotential(Potential):
    """native 염기쌍 인력 (Lennard-Jones 12-6 우물, 절단 거리 적용).

        E = 4ε[(σ/r)^12 - (σ/r)^6],   최소점 r=2^(1/6)σ 에서 E=-ε
    수소결합/적층 안정화를 단순화한 항으로, Q-score(접힘 정도)의 물리적 구동력이다.
    r^-6 인력 꼬리는 10-12 보다 사정거리가 길어 펼친 사슬의 접촉 형성을 잘 포착한다.
    """

    name = "pairing"

    def __init__(self, native_pairs: list[tuple[int, int]],
                 eps_pair: float = 8.0, sigma: float = 0.9,
                 cutoff: float = 2.5) -> None:
        self.pairs = native_pairs
        self.eps = eps_pair
        self.sigma = sigma
        self.rc = cutoff * sigma
        sr6c = (sigma / self.rc) ** 6
        self.eshift = 4 * eps_pair * (sr6c**2 - sr6c)
        if native_pairs:
            arr = np.array(native_pairs)
            self.I, self.J = arr[:, 0], arr[:, 1]
        else:
            self.I = self.J = np.array([], dtype=int)

    def energy(self, positions: np.ndarray) -> float:
        if len(self.I) == 0:
            return 0.0
        d = positions[self.I] - positions[self.J]
        r = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        sr6 = (self.sigma / r) ** 6
        e = 4 * self.eps * (sr6**2 - sr6) - self.eshift
        return float(np.sum(np.where(r < self.rc, e, 0.0)))

    def force(self, positions: np.ndarray) -> np.ndarray:
        f = np.zeros_like(positions)
        if len(self.I) == 0:
            return f
        d = positions[self.I] - positions[self.J]
        r = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        sr6 = (self.sigma / r) ** 6
        dEdr = (24 * self.eps / r) * (sr6 - 2 * sr6**2)
        fvec = (dEdr / r)[:, None] * d
        fvec[r >= self.rc] = 0.0
        np.add.at(f, self.I, -fvec)
        np.add.at(f, self.J, fvec)
        return f


class ExcludedVolumePotential(Potential):
    """비결합·비native 쌍의 WCA 반발 (순수 척력, 비드 겹침 방지)."""

    name = "excluded_volume"

    def __init__(self, n_beads: int, native_pairs: list[tuple[int, int]],
                 eps_ev: float = 1.0, sigma: float = 0.9) -> None:
        self.eps = eps_ev
        self.sigma = sigma
        self.rc = 2 ** (1 / 6) * sigma              # WCA 절단 거리
        native = {tuple(sorted(p)) for p in native_pairs}
        pairs = [(i, j) for i in range(n_beads)
                 for j in range(i + 2, n_beads) if (i, j) not in native]
        if pairs:
            arr = np.array(pairs)
            self.I, self.J = arr[:, 0], arr[:, 1]
        else:
            self.I = self.J = np.array([], dtype=int)

    def energy(self, positions: np.ndarray) -> float:
        if len(self.I) == 0:
            return 0.0
        d = positions[self.I] - positions[self.J]
        r = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        sr6 = (self.sigma / r) ** 6
        e = 4 * self.eps * (sr6**2 - sr6) + self.eps
        return float(np.sum(np.where(r < self.rc, e, 0.0)))

    def force(self, positions: np.ndarray) -> np.ndarray:
        f = np.zeros_like(positions)
        if len(self.I) == 0:
            return f
        d = positions[self.I] - positions[self.J]
        r = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        sr6 = (self.sigma / r) ** 6
        dEdr = -(24 * self.eps / r) * (2 * sr6**2 - sr6)
        fvec = (dEdr / r)[:, None] * d
        fvec[r >= self.rc] = 0.0
        np.add.at(f, self.I, -fvec)
        np.add.at(f, self.J, fvec)
        return f


class ElectrostaticPotential(Potential):
    """Debye-Huckel 차폐 쿨롱 (모든 비드는 인산기로 음전하).

    E = l_B Σ q_i q_j exp(-r/λ_D) / r.  λ_D(Debye 길이)는 염 농도에 따라 변한다.
    """

    name = "electrostatic"

    def __init__(self, n_beads: int, bjerrum: float = 0.7,
                 debye_length: float = 1.0, charge: float = 1.0,
                 cutoff: float = 8.0) -> None:
        self.lb = bjerrum
        self.ld = debye_length
        self.q = charge
        self.rc = cutoff
        pairs = [(i, j) for i in range(n_beads) for j in range(i + 2, n_beads)]
        arr = np.array(pairs) if pairs else np.zeros((0, 2), dtype=int)
        self.I, self.J = arr[:, 0], arr[:, 1]

    def energy(self, positions: np.ndarray) -> float:
        if len(self.I) == 0:
            return 0.0
        d = positions[self.I] - positions[self.J]
        r = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        pref = self.lb * self.q ** 2
        e = pref * np.exp(-r / self.ld) / r
        return float(np.sum(np.where(r < self.rc, e, 0.0)))

    def force(self, positions: np.ndarray) -> np.ndarray:
        f = np.zeros_like(positions)
        if len(self.I) == 0:
            return f
        d = positions[self.I] - positions[self.J]
        r = np.maximum(np.linalg.norm(d, axis=1), 1e-6)
        pref = self.lb * self.q ** 2
        screen = np.exp(-r / self.ld)
        dEdr = -pref * screen * (1.0 / (self.ld * r) + 1.0 / r**2)
        fvec = (dEdr / r)[:, None] * d
        fvec[r >= self.rc] = 0.0
        np.add.at(f, self.I, -fvec)
        np.add.at(f, self.J, fvec)
        return f


# ----------------------------------------------------------------------
# 전체 에너지 함수 (조합)
# ----------------------------------------------------------------------
class EnergyFunction:
    """여러 Potential 을 조합하여 전체 에너지와 힘을 계산하는 클래스."""

    def __init__(self, dna: DNASequence, *,
                 k_bond: float = 100.0, b0: float = 1.0,
                 k_angle: float = 1.0,
                 eps_pair: float = 8.0, sigma_pair: float = 0.9, cutoff_pair: float = 2.5,
                 eps_ev: float = 1.0, sigma_ev: float = 0.9,
                 use_electrostatics: bool = False,
                 debye_length: float = 1.0, bjerrum: float = 0.7) -> None:
        self.dna = dna
        n = dna.length
        self.bond = BondPotential(k_bond, b0)
        self.angle = AnglePotential(k_angle)
        self.pairing = PairingPotential(dna.native_pairs, eps_pair, sigma_pair, cutoff_pair)
        self.excluded = ExcludedVolumePotential(n, dna.native_pairs, eps_ev, sigma_ev)
        self.terms: list[Potential] = [self.bond, self.angle,
                                       self.pairing, self.excluded]
        if use_electrostatics:
            self.electro = ElectrostaticPotential(n, bjerrum, debye_length)
            self.terms.append(self.electro)
        else:
            self.electro = None

    # 김세윤 담당 핵심 함수 -------------------------------------------------
    def calc_bond_energy(self, positions: np.ndarray) -> float:
        return self.bond.energy(positions)

    def calc_angle_energy(self, positions: np.ndarray) -> float:
        return self.angle.energy(positions)

    def calc_pairing_energy(self, positions: np.ndarray) -> float:
        return self.pairing.energy(positions)

    def calc_total_energy(self, positions: np.ndarray) -> float:
        return float(sum(term.energy(positions) for term in self.terms))

    # 힘 (Langevin 적분기에서 사용) ---------------------------------------
    def compute_total_force(self, positions: np.ndarray) -> np.ndarray:
        f = np.zeros_like(positions)
        for term in self.terms:
            f += term.force(positions)
        return f

    def energy_decomposition(self, positions: np.ndarray) -> dict[str, float]:
        return {term.name: term.energy(positions) for term in self.terms}


def _numerical_force(energy_fn, positions: np.ndarray, h: float = 1e-5) -> np.ndarray:
    """중앙 차분으로 F = -∇E 를 계산한다 (해석적 미분 검증/대체용)."""
    f = np.zeros_like(positions)
    flat = positions.ravel()
    for k in range(flat.size):
        orig = flat[k]
        flat[k] = orig + h
        e_plus = energy_fn(positions)
        flat[k] = orig - h
        e_minus = energy_fn(positions)
        flat[k] = orig
        f.ravel()[k] = -(e_plus - e_minus) / (2 * h)
    return f


if __name__ == "__main__":
    from sequence import benchmark_sequences
    from chain import BeadChain

    dna = benchmark_sequences()["A"]
    chain = BeadChain(dna, rng=np.random.default_rng(0))
    chain.create_initial_chain("extended")
    ef = EnergyFunction(dna)

    print("에너지 분해:", {k: round(v, 3)
                          for k, v in ef.energy_decomposition(chain.positions).items()})
    print("전체 에너지:", round(ef.calc_total_energy(chain.positions), 3))

    # 해석적 힘 vs 수치 미분 검증
    f_ana = ef.compute_total_force(chain.positions)
    f_num = _numerical_force(ef.calc_total_energy, chain.positions)
    err = np.max(np.abs(f_ana - f_num))
    print("해석적 힘 vs 수치 미분 최대 오차:", f"{err:.2e}")

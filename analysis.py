"""
analysis.py
===========
시뮬레이션 궤적을 분석하는 모듈. 접힘 정도(Q-score), 에너지 변화, 형성된 염기쌍 수,
상태 전이(Markov 상태 모델), 자유에너지(WHAM)를 계산한다.

담당: 김세윤 (24023)
관련 함수: calc_q_score, calc_energy_trace

추가 분석 클래스:
  - NativeContactQ : 매끄러운 접힘 정도 CV (umbrella 바이어스에 사용, 기울기 제공)
  - MarkovStateModel : 전이 행렬, 정상분포, 평균 첫 도달 시간(MFPT)
  - WHAM : umbrella sampling 히스토그램으로부터 자유에너지 프로파일 복원
"""

from __future__ import annotations
import numpy as np


# ----------------------------------------------------------------------
# 접힘 정도 (Q-score)
# ----------------------------------------------------------------------
def calc_q_score(positions: np.ndarray,
                 native_pairs: list[tuple[int, int]],
                 cutoff: float = 1.5) -> float:
    """형성될 수 있는 줄기 염기쌍 중 실제로 가까운 거리에 놓인 비율(0~1).

    Q≈1 이면 접힌 상태, Q≈0 이면 펼친 상태로 해석한다.
    """
    if not native_pairs:
        return 0.0
    formed = 0
    for i, j in native_pairs:
        if np.linalg.norm(positions[i] - positions[j]) < cutoff:
            formed += 1
    return formed / len(native_pairs)


def count_native_pairs(positions: np.ndarray,
                       native_pairs: list[tuple[int, int]],
                       cutoff: float = 1.5) -> int:
    """형성된 native 염기쌍의 개수."""
    return sum(
        1 for i, j in native_pairs
        if np.linalg.norm(positions[i] - positions[j]) < cutoff
    )


def calc_energy_trace(trajectory: list[np.ndarray], energy_fn) -> np.ndarray:
    """궤적의 각 프레임에 대한 전체 에너지 시계열을 반환한다."""
    return np.array([energy_fn.calc_total_energy(p) for p in trajectory])


class NativeContactQ:
    """매끄러운 접힘 정도 CV 와 그 기울기(∂Q/∂x)를 제공하는 클래스.

    접촉 함수:  q_ij = 1 / (1 + exp(beta (r_ij - r_c)))
    Q = (1/M) Σ_ij q_ij  →  0(펼침)~1(접힘) 사이의 연속 값.
    umbrella sampling 의 집단 변수로 사용한다.
    """

    def __init__(self, native_pairs: list[tuple[int, int]],
                 r_c: float = 1.5, beta: float = 6.0) -> None:
        self.pairs = native_pairs
        self.r_c = r_c
        self.beta = beta
        self.M = max(len(native_pairs), 1)

    def value(self, positions: np.ndarray) -> float:
        q = 0.0
        for i, j in self.pairs:
            r = np.linalg.norm(positions[i] - positions[j])
            q += 1.0 / (1.0 + np.exp(self.beta * (r - self.r_c)))
        return q / self.M

    def gradient(self, positions: np.ndarray) -> np.ndarray:
        """∂Q/∂x 를 (N, dim) 배열로 반환한다."""
        grad = np.zeros_like(positions)
        for i, j in self.pairs:
            d = positions[i] - positions[j]
            r = max(np.linalg.norm(d), 1e-9)
            e = np.exp(self.beta * (r - self.r_c))
            # dq/dr = -beta·e / (1+e)^2
            dqdr = -self.beta * e / (1.0 + e) ** 2 / self.M
            rhat = d / r
            grad[i] += dqdr * rhat
            grad[j] -= dqdr * rhat
        return grad


# ----------------------------------------------------------------------
# Markov 상태 모델
# ----------------------------------------------------------------------
class MarkovStateModel:
    """1차원 집단 변수(Q)를 상태로 이산화하여 MSM 을 구축하는 클래스.

    전이 행렬 T_ij = (i→j 전이 횟수) / (i 에서의 총 전이 횟수) 를 lag time τ 로 계산하고,
    정상분포와 평균 첫 도달 시간(MFPT)을 추정한다.
    """

    def __init__(self, n_states: int = 10, q_range: tuple[float, float] = (0.0, 1.0)) -> None:
        self.n_states = n_states
        self.edges = np.linspace(q_range[0], q_range[1], n_states + 1)
        self.T: np.ndarray | None = None
        self.dt_per_frame = 1.0

    def assign_states(self, q_series: np.ndarray) -> np.ndarray:
        """Q 시계열을 상태 인덱스(0..n_states-1)로 이산화한다."""
        states = np.digitize(q_series, self.edges) - 1
        return np.clip(states, 0, self.n_states - 1)

    def build(self, q_series: np.ndarray, lag: int = 1) -> np.ndarray:
        """전이 횟수 행렬 → 행 정규화된 전이확률 행렬 T 를 구축한다."""
        states = self.assign_states(np.asarray(q_series))
        counts = np.zeros((self.n_states, self.n_states))
        for a, b in zip(states[:-lag], states[lag:]):
            counts[a, b] += 1
        # 가역성 보정(대칭화)으로 안정적인 정상분포를 얻는다.
        counts = counts + counts.T
        self.counts = counts
        row = counts.sum(axis=1, keepdims=True)
        T = np.zeros_like(counts)
        nz = row[:, 0] > 0
        T[nz] = counts[nz] / row[nz]
        # 방문되지 않은 상태(빈 행)는 자기흡수 상태로 두어 확률행렬을 유지한다.
        for i in np.where(~nz)[0]:
            T[i, i] = 1.0
        self.T = T
        self.lag = lag
        return self.T

    def stationary_distribution(self) -> np.ndarray:
        """정상분포를 구한다.

        대칭화된 카운트 행렬 C(=C^T)로 만든 전이행렬은 세부균형을 만족하므로
        정상분포는 π_i ∝ Σ_j C_ij (행 합) 으로 정확히 주어진다. 이는 고유값 1 이
        축퇴된 경우(미방문 상태)에도 안정적이다. 미방문 상태는 π=0.
        """
        assert self.T is not None, "먼저 build() 를 호출하세요."
        counts = getattr(self, "counts", None)
        if counts is not None and counts.sum() > 0:
            deg = counts.sum(axis=1)
            return deg / deg.sum()
        # 폴백: 좌고유벡터
        vals, vecs = np.linalg.eig(self.T.T)
        idx = np.argmin(np.abs(vals - 1.0))
        pi = np.abs(np.real(vecs[:, idx]))
        return pi / pi.sum()

    def free_energy(self) -> np.ndarray:
        """정상분포로부터 상태별 자유에너지 F = -kT ln(pi) (kT=1).

        미방문 상태(π=0)는 NaN 으로 두어 그래프에서 제외한다.
        """
        pi = self.stationary_distribution()
        f = np.full_like(pi, np.nan, dtype=float)
        nz = pi > 0
        f[nz] = -np.log(pi[nz])
        f[nz] -= np.nanmin(f[nz])
        return f

    def mfpt(self, target: int) -> np.ndarray:
        """각 상태에서 target 상태까지의 평균 첫 도달 시간(프레임 단위).

        선형 방정식  m_i = 1 + Σ_{j≠target} T_ij m_j  를 푼다.
        target 에 도달할 수 없는(미방문/단절) 상태는 NaN 으로 둔다.
        """
        assert self.T is not None
        n = self.n_states
        out = np.full(n, np.nan)
        counts = getattr(self, "counts", None)
        populated = (counts.sum(axis=1) > 0) if counts is not None \
            else np.ones(n, dtype=bool)
        if not populated[target]:
            return out  # target 미방문 → 정의 불가

        # target 과 연결된(가역이므로 무방향) 성분만 BFS 로 모은다.
        adj = (self.counts > 0)
        seen = {target}
        stack = [target]
        while stack:
            u = stack.pop()
            for v in np.where(adj[u])[0]:
                if v not in seen and populated[v]:
                    seen.add(v)
                    stack.append(v)

        others = sorted(s for s in seen if s != target)
        out[target] = 0.0
        if not others:
            return out
        idx = {s: k for k, s in enumerate(others)}
        A = np.eye(len(others))
        b = np.ones(len(others))
        for s in others:
            for j in others:
                A[idx[s], idx[j]] -= self.T[s, j]
        m = np.linalg.solve(A, b)
        for s in others:
            out[s] = m[idx[s]] * self.lag
        return out

    def state_q_centers(self) -> np.ndarray:
        return 0.5 * (self.edges[:-1] + self.edges[1:])


# ----------------------------------------------------------------------
# WHAM (Weighted Histogram Analysis Method)
# ----------------------------------------------------------------------
class WHAM:
    """Umbrella sampling 창들의 히스토그램으로부터 편향되지 않은 자유에너지(PMF)를
    복원하는 Weighted Histogram Analysis Method (Kumar et al., 1992).
    """

    def __init__(self, bin_edges: np.ndarray, kT: float = 1.0) -> None:
        self.bin_edges = bin_edges
        self.centers = 0.5 * (bin_edges[:-1] + bin_edges[1:])
        self.kT = kT

    def solve(self, samples: list[np.ndarray],
              centers: list[float], k_bias: list[float],
              max_iter: int = 100000, tol: float = 1e-7) -> np.ndarray:
        """각 창의 CV 샘플(samples), 바이어스 중심(centers), 강도(k_bias)로부터 PMF 복원.

        반환: 각 bin 의 자유에너지 F(Q) (최소값 0 으로 정렬, kT 단위).
        """
        n_bins = len(self.centers)
        n_win = len(samples)
        # 각 창의 bin 별 히스토그램 카운트 및 표본 수
        hist = np.zeros((n_win, n_bins))
        N = np.zeros(n_win)
        for w, s in enumerate(samples):
            h, _ = np.histogram(s, bins=self.bin_edges)
            hist[w] = h
            N[w] = h.sum()
        total_hist = hist.sum(axis=0)

        # 창 w 가 bin x 에 가하는 편향 에너지 (kT 단위)
        bias = np.zeros((n_win, n_bins))
        for w in range(n_win):
            bias[w] = 0.5 * k_bias[w] * (self.centers - centers[w]) ** 2 / self.kT

        f = np.zeros(n_win)             # 창별 자유에너지 상수
        for _ in range(max_iter):
            # P(x) = Σ_x h(x) / Σ_w N_w exp(f_w - bias_w(x))
            denom = (N[:, None] * np.exp(f[:, None] - bias)).sum(axis=0)
            denom = np.where(denom > 1e-300, denom, 1e-300)
            P = total_hist / denom
            P = np.where(np.isfinite(P), P, 0.0)
            # f_w = -ln Σ_x P(x) exp(-bias_w(x))
            new_f = -np.log((P[None, :] * np.exp(-bias)).sum(axis=1) + 1e-300)
            new_f -= new_f[0]
            if np.max(np.abs(new_f - f)) < tol:
                f = new_f
                break
            f = new_f

        P = np.where(P > 1e-300, P, 1e-300)
        pmf = -self.kT * np.log(P)
        # 표본이 없는 bin 은 제외하고 최소값을 0 으로 맞춘다.
        valid = total_hist > 0
        pmf[~valid] = np.nan
        pmf -= np.nanmin(pmf)
        return pmf


if __name__ == "__main__":
    # 합성 데이터로 MSM 동작 확인
    rng = np.random.default_rng(0)
    q = np.clip(np.cumsum(rng.normal(0, 0.05, 5000)) % 1.0, 0, 1)
    msm = MarkovStateModel(n_states=8)
    msm.build(q, lag=1)
    print("정상분포 합:", round(msm.stationary_distribution().sum(), 4))
    print("MFPT(→마지막 상태) 형태:", msm.mfpt(7).shape)

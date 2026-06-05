"""
sequence.py
===========
DNA 서열을 저장하고 줄기(stem), 루프(loop), 상보 염기쌍 정보를 관리하는 모듈.

담당: 장민서 (24091)
관련 함수: is_valid_sequence, get_complement_base, find_native_pairs

본 모듈은 입력된 단일가닥 DNA 서열이 헤어핀(hairpin) 구조를 만들 수 있는지
검사하고, 줄기 영역에서 형성될 수 있는 상보 염기쌍(native pair)의 인덱스 목록을
계산한다. 이후 chain / energy / simulation 모듈은 이 정보를 사용한다.
"""

from __future__ import annotations
from dataclasses import dataclass, field


# 5' -> 3' Watson-Crick 상보 규칙. (단일가닥이므로 자기상보 줄기를 가정)
COMPLEMENT = {"A": "T", "T": "A", "G": "C", "C": "G"}
VALID_BASES = set(COMPLEMENT.keys())


@dataclass
class DNASequence:
    """단일가닥 DNA 서열과 헤어핀 구조 정보를 담는 클래스.

    Attributes
    ----------
    sequence : str
        5' -> 3' 방향의 DNA 서열 문자열 (예: "GCGCTTTTGCGC").
    loop_len : int
        루프(접혀 돌아가는 연결 구간)의 염기 수. 지정하지 않으면
        대칭 헤어핀을 가정하여 자동 추정한다.
    name : str
        벤치마크 식별용 이름.
    """

    sequence: str
    loop_len: int | None = None
    name: str = ""

    # 내부 계산 결과 (post_init 에서 채워짐)
    stem_len: int = field(init=False, default=0)
    native_pairs: list[tuple[int, int]] = field(init=False, default_factory=list)

    def __post_init__(self) -> None:
        self.sequence = self.sequence.upper().replace(" ", "")
        if not self.is_valid_sequence():
            raise ValueError(f"유효하지 않은 DNA 서열입니다: {self.sequence!r}")
        self._infer_architecture()
        self.native_pairs = self.find_native_pairs()

    # ------------------------------------------------------------------
    # 장민서 담당 핵심 함수
    # ------------------------------------------------------------------
    def is_valid_sequence(self) -> bool:
        """서열이 A/T/G/C 로만 이루어졌고 길이가 충분한지 검사한다."""
        if len(self.sequence) < 4:
            return False
        return all(base in VALID_BASES for base in self.sequence)

    @staticmethod
    def get_complement_base(base: str) -> str:
        """주어진 염기의 Watson-Crick 상보 염기를 반환한다."""
        base = base.upper()
        if base not in COMPLEMENT:
            raise ValueError(f"알 수 없는 염기: {base!r}")
        return COMPLEMENT[base]

    def find_native_pairs(self) -> list[tuple[int, int]]:
        """헤어핀 줄기에서 형성될 수 있는 상보 염기쌍의 인덱스 목록을 반환한다.

        5' 쪽 줄기의 i 번째 염기와 3' 쪽 줄기의 대칭 위치 염기가 상보적이면
        (i, j) 를 native pair 로 등록한다. 접힘 정도(Q-score)의 기준이 된다.
        """
        n = len(self.sequence)
        pairs: list[tuple[int, int]] = []
        for k in range(self.stem_len):
            i = k                      # 5' 줄기 (앞쪽)
            j = n - 1 - k              # 3' 줄기 (뒤쪽)
            if self.sequence[i] == self.get_complement_base(self.sequence[j]):
                pairs.append((i, j))
        return pairs

    # ------------------------------------------------------------------
    # 구조 해석 보조 함수 (생물학적 가정 정리)
    # ------------------------------------------------------------------
    def _infer_architecture(self) -> None:
        """루프 길이로부터 줄기 길이를 추정한다. 대칭 헤어핀을 가정한다.

        loop_len 이 주어지지 않으면, 양쪽 끝에서 안쪽으로 들어가며 상보쌍이
        끊기는 지점을 줄기 끝으로 보고 루프를 추정한다.
        """
        n = len(self.sequence)
        if self.loop_len is not None:
            self.stem_len = (n - self.loop_len) // 2
            return

        # 자동 추정: 끝에서부터 상보쌍이 유지되는 최대 길이를 줄기로 본다.
        k = 0
        while k < n // 2:
            i, j = k, n - 1 - k
            if self.sequence[i] == self.get_complement_base(self.sequence[j]):
                k += 1
            else:
                break
        self.stem_len = k
        self.loop_len = n - 2 * k

    @property
    def length(self) -> int:
        return len(self.sequence)

    @property
    def stem_indices(self) -> tuple[list[int], list[int]]:
        """(5' 줄기 인덱스, 3' 줄기 인덱스) 를 반환한다."""
        five = list(range(self.stem_len))
        three = list(range(self.length - self.stem_len, self.length))
        return five, three

    @property
    def loop_indices(self) -> list[int]:
        return list(range(self.stem_len, self.length - self.stem_len))

    def summary(self) -> str:
        return (
            f"[{self.name or 'DNA'}] {self.sequence} "
            f"(N={self.length}, stem={self.stem_len}bp, loop={self.loop_len}nt, "
            f"native_pairs={len(self.native_pairs)})"
        )


# 계획서 2-1 절의 벤치마크 서열 A/B/C
def benchmark_sequences() -> dict[str, DNASequence]:
    """계획서에 제시된 세 가지 벤치마크 헤어핀 서열을 생성한다."""
    return {
        "A": DNASequence("GCGC" + "TTTT" + "GCGC", loop_len=4, name="서열A(4bp stem)"),
        "B": DNASequence("GCCGCC" + "TTTT" + "GGCGGC", loop_len=4, name="서열B(6bp stem)"),
        "C": DNASequence("GCGCGCGC" + "TTTT" + "GCGCGCGC", loop_len=4, name="서열C(8bp stem)"),
    }


if __name__ == "__main__":
    for seq in benchmark_sequences().values():
        print(seq.summary())
        print("  native pairs:", seq.native_pairs)

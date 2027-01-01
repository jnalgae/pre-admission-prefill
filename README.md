# Pre-admission Prefill: 승인 차단된 요청을 미리 프리필하는 vLLM 스케줄러

## 요약

vLLM은 대기열 맨 앞 요청의 입력 전체를 담을 KV 메모리가 없으면 승인을 미루며, 그동안 남은 메모리와 계산 자원은 쓰이지 않는다.

Pre-admission prefill 방식은 이 요청을 승인하기 전부터 남은 메모리에 조금씩 프리필하고, 뒤의 요청은 1개까지만 먼저 승인한다. 포화 부하의 0.7배와 0.85배에서 얻은 결과는 다음과 같다.

- 평균 TTFT(첫 토큰까지의 시간)를 기본 vLLM보다 각각 **30%, 39%** 줄였다.

- 이는 선점 기반 backfill이 얻는 단축량의 82%와 96%다.

- 선점 횟수와 TPOT(첫 토큰 이후 토큰당 평균 시간)는 기본 vLLM 수준을 유지했다.

이 저장소는 vLLM v0.30.0(`9ed533eb4a`)의 전체 소스에 본 방식과 비교 대상을 더한 것이다. 대부분은 원본 파일이며, 바뀐 코드 파일은 12개다([원본 대비 변경 보기](https://github.com/jnalgae/pre-admission-prefill/compare/aba062e...main)).

<br>

## 1. 배경 및 문제

vLLM은 대기열의 요청을 도착 순서대로 승인하며, 맨 앞 요청이 승인되지 않으면 뒤의 요청도 승인하지 않는다. 승인 규칙은 두 가지다.

- **전체 입력 기준 승인(기본값):** 입력 전체의 KV를 저장할 빈 블록이 있어야 승인한다.

- **청크 기준 승인:** 이번 스텝에 처리할 청크의 블록만 있으면 승인한다. 이후 블록이 모자라면 가장 늦게 승인된 요청을 선점한다.

두 규칙 사이에는 대기 비용과 선점 비용의 상충이 있다. vLLM v0.30.0에서 같은 요청 414개로 비교한 결과는 다음과 같다.

- **전체 입력 기준 승인은 오래 기다린다.** 전체 스텝의 33%에서 맨 앞 요청이 승인되지 못했고(승인 차단), 요청 대기 시간의 42.7%가 이 구간에서 생겼다.

- **청크 기준 승인은 자주 선점한다.** 짧은 요청(4K 이하)의 TTFT 중앙값을 4.2초에서 3.7초로 줄였지만, 선점이 4번에서 163번으로 늘어 긴 요청(12K 초과)의 TTFT p90이 33.7초에서 38.0초로 늘었다.

한편 승인 차단 구간의 스텝은 주로 디코드만 수행한다. 스텝당 토큰 한도 2,048개 중 중앙값 2,039개가 쓰이지 않았고, Tensor Core 사용률은 13.2%였다. 본 방식은 이 구간에 남는 블록과 계산 자원을 활용한다.

<br>

## 2. 방법

### 2.1 승인 전 프리필

전체 입력 기준 승인의 조건은 그대로 두고, 승인 차단된 맨 앞 요청의 입력 일부를 매 스텝 디코드 배치에 함께 넣어 계산한다.

이때 승인된 요청의 남은 프리필과 다음 토큰에 필요한 블록은 남겨 두고, 나머지 빈 블록만 사용한다. 이전 대화의 KV가 CPU에 남아 있는 요청은 기본 vLLM처럼 승인될 때 불러온다.

![Pre-admission prefill 동작](figs/method_overview.png)

**그림 1. 승인 차단된 맨 앞 요청 H의 처리 과정.** 위는 스텝별로 계산하는 요청, 아래는 KV 메모리 사용량이다. A와 B는 실행 중인 요청, h1~h6은 H의 승인 전 청크다. 메모리 크기와 스텝 수는 예시다.

기본 vLLM에서는 A가 종료되어 H가 스케줄된 뒤에야 입력 전체를 프리필한다(그림 1a).

Pre-admission prefill 방식에서는 H가 기다리는 동안 계산한 KV를 재사용하고 남은 입력만 프리필하므로, 첫 토큰이 그만큼 일찍 나온다(그림 1b).

### 2.2 청크 크기

청크 크기는 `128 − 디코드 요청 수`로 정해, 스텝의 총 토큰 수가 128을 넘지 않게 한다.

![청크 크기 기준](figs/chunk_basis.png)

**그림 2. 청크 크기의 근거.** (a) Qwen2.5-7B의 행렬 곱 28층만 따로 잰 시간. (b)(c) 0.7배 부하에서 기준 크기를 바꾼 결과. 청크 크기의 영향만 보기 위해 backfill은 끄고 비교했다.

GPU는 행렬 곱을 타일 단위로 처리하므로, 시간이 토큰 수에 따라 계단처럼 늘어난다([tile quantization](https://docs.nvidia.com/deeplearning/performance/dl-performance-matrix-multiplication/index.html#tile-quant)).

실험 환경에서는 토큰 64개마다 시간이 뛴다. 디코드 10개인 스텝을 128토큰까지 채우면 6.1ms가 늘지만, 1토큰만 더 넘어도 5.6ms가 추가된다(그림 2a).

계단 직전인 64, 128, 192 중에서는 128의 평균 TTFT가 가장 낮았다(그림 2b). 64는 미리 계산하는 양이 적고, 192는 디코드를 더 늦춰(그림 2c) 실행 중인 요청의 블록도 늦게 풀린다.

### 2.3 TBT 보호

승인 전 청크는 같은 스텝의 디코드를 늦춰 TBT(연속한 두 출력 토큰 사이의 시간)를 늘린다. 따라서 다음 중 하나에 해당하는 스텝에서는 승인 전 프리필을 하지 않는다.

- 청크를 얹으면 스텝 시간이나 디코드 중인 요청의 평균 TBT가 190ms를 넘을 것으로 예측된다.

- 승인된 요청의 프리필이 진행 중이다.

190ms는 성인의 평균 읽기 속도인 분당 238단어(Brysbaert, 2019)를 단어당 1.3토큰으로 환산해 정했다.

### 2.4 블록 반납

실행 중인 요청의 블록이 모자라면, 맨 앞 요청은 미리 계산한 블록을 뒤쪽부터 모자란 만큼만 반납한다. 앞부분의 KV는 남아 다시 쓸 수 있고, 실행 중인 요청은 멈추지 않는다.

이후 승인된 요청이 블록을 해제하면 승인 전 프리필을 재개하며, GPU에서 사라진 KV가 CPU에 남아 있으면 빈 블록에 들어가는 만큼 나눠 불러온다.

### 2.5 제한된 backfill

맨 앞 요청이 승인 차단되면, 바로 뒤의 요청 1개만 먼저 승인한다. 이 요청은 차단 시점의 빈 블록 안에 들어가야 하며, 맨 앞 요청의 자리를 만들기 위해 선점하지 않는다.

1개로 제한한 이유는 맨 앞 요청을 보호하기 위해서다. 먼저 승인한 요청이 많을수록 블록이 늦게 풀려 맨 앞 요청의 승인이 늦어진다.

0.7배에서 개수 제한이 없는 경우와 비교하면(초기 구현, 각 1회 실행), 1개로 제한했을 때 입력이 가장 긴 맨 앞 요청 10개의 TTFT는 평균 2.1초 줄었고, 전체 평균 TTFT는 0.2초 늘어나는 데 그쳤다. 1개만 허용해도 선점 기반 backfill이 얻는 TTFT 단축의 대부분을 얻는다(4절).

### 2.6 디코드와 프리필의 attention 분리

한 번의 FlashAttention-2 호출에 문맥이 긴 프리필 청크가 섞이면 디코드까지 느려지므로, 두 번의 호출로 나눠 계산한다. 실험에서는 세 방식 모두에 적용했다.

<br>

## 3. 실험 설정

| 항목 | 설정 |
|---|---|
| 모델 / GPU | Qwen2.5-7B-Instruct (BF16) / RTX PRO 4000 Blackwell 24GB |
| KV 메모리 | GPU 94,624토큰, CPU 오프로딩 8GB (LRU) |
| 워크로드 | Mooncake 대화 트레이스, 32K 토큰 초과 대화 제외 (입력 중앙값 약 5K, p99 약 29K) |
| 부하 | 포화의 0.5배 (시드 1개), 0.7배와 0.85배 (도착 시드 3개) |
| 측정 구간 | 1,200~2,400초에 제출된 요청 |

**비교 대상.** 세 방식은 모두 전체 입력 기준 승인을 쓰며, 맨 앞 요청이 승인 차단되었을 때의 동작이 다르다.

| 방식 | 뒤 요청의 승인 | 맨 앞 요청을 위한 선점 |
|---|---|---|
| 기본 vLLM | 하지 않음 | 없음 |
| 선점 기반 backfill | 들어갈 수 있는 요청을 모두 먼저 승인 | 있음 |
| Pre-admission prefill | 바로 뒤의 1개만 먼저 승인 | 없음 |

선점 기반 backfill은 FlashGen(ASPLOS '25)의 스케줄러인 FlashGen-Sched의 순서 변경과 기아 방지 선점 규칙을 논문과 공개 코드(LMServe)를 바탕으로 vLLM에 구현한 것이다. 다단 KV 캐시인 FlashGen-Cache는 구현하지 않았고, 세 방식 모두 vLLM의 CPU 오프로딩을 사용했다.

<br>

## 4. 결과

![세 방식 비교](figs/seed_compare.png)

**그림 3. 세 방식의 비교.** 막대는 시드 3개의 평균, 선은 최솟값과 최댓값이다. (d)는 같은 시드의 기본 vLLM을 1로 두고 나타낸 값이다. 모든 지표는 낮을수록 좋다.

### 4.1 첫 토큰 지연

Pre-admission prefill 방식은 평균 TTFT를 0.7배에서 8.0초에서 5.6초로, 0.85배에서 48.7초에서 29.5초로 줄였다(그림 3a). 선점 기반 backfill(5.1초, 28.6초)보다는 조금 높다.

P99 TTFT는 0.7배에서 24초로 가장 낮고, 0.85배에서는 선점 기반 backfill과 같은 116초다(그림 3b).

0.5배에서는 승인 차단이 드물어 세 방식의 평균 TTFT가 2.1~2.3초로 비슷하다.

### 4.2 출력 품질

**선점 기반 backfill은 출력을 자주, 오래 멈춘다.** TTFT를 줄이는 대신 출력 중인 요청을 선점하기 때문이다. 0.85배의 선점 횟수는 750번으로 기본 vLLM(16번)의 40배가 넘는다(그림 3f).

그 영향은 출력이 멈추는 시간에서 드러난다. TBT가 190ms를 넘은 횟수는 기본 vLLM의 1.05배로 비슷하지만(그림 3d), 1초를 넘은 횟수는 518번으로 기본 vLLM(9번)의 50배가 넘는다(그림 3e).

출력이 느려지는 횟수는 비슷해도 한 번 멈출 때 훨씬 오래 멈춘다는 뜻이다. 선점된 요청은 다시 승인될 때까지 토큰을 내지 못한다.

평균 TPOT도 137ms(중앙값 79ms)로 기본 vLLM의 74ms(68ms)보다 높다(그림 3c). 0.7배에서는 평균 TPOT의 차이가 작지만, TBT가 1초를 넘은 횟수는 69번으로 기본 vLLM(3번)보다 많다.

**Pre-admission prefill 방식은 출력 품질을 기본 vLLM 수준으로 유지한다.** 0.85배에서 선점은 17번, TBT가 1초를 넘은 횟수는 12번, 평균 TPOT는 71ms(중앙값 65ms)다.

TBT가 190ms를 넘은 횟수는 세 방식 중 가장 적어, 기본 vLLM보다 0.7배에서 15%, 0.85배에서 18% 줄었다.

### 4.3 비용

승인 전 청크가 디코드 스텝에 함께 실리므로, 0.7배에서 TBT p90은 기본 vLLM의 36ms에서 47ms로 늘어난다. 0.85배에서는 51ms로 기본 vLLM(54ms)과 비슷하다.

스케줄러의 `schedule()` 호출 시간은 0.85배(시드 1개)에서 평균 1.26ms로 기본 vLLM(0.97ms)보다 0.29ms 길며, 평균 스텝 시간의 1.8%다.

### 4.4 정리

Pre-admission prefill 방식은 실행 중인 요청을 맨 앞 요청을 위해 선점하지 않고도 선점 기반 backfill에 가까운 TTFT를 얻는다.

<br>

## 5. 코드

### 5.1 바뀐 파일

| 파일 | 내용 |
|---|---|
| `vllm/v1/core/sched/shadow_prefill.py` | 승인 전 프리필, 블록 반납, 제한된 backfill (신규) |
| `vllm/v1/core/sched/scheduler.py` | 스케줄러 연결 |
| `vllm/v1/core/kv_cache_manager.py`, `single_type_kv_cache_manager.py` | 뒤쪽부터 블록 반납 |
| `vllm/v1/attention/backends/flash_attn.py` | 디코드·프리필 분리 호출 |
| `vllm/distributed/kv_transfer/.../offloading*` | CPU에 남은 KV를 나눠 다시 읽기 |
| `vllm/v1/core/sched/preemptive_backfill.py` | 비교 대상인 선점 기반 backfill (신규) |
| `tests/v1/core/test_shadow_prefill.py`, `test_preemptive_backfill.py` | 단위 테스트 |

코드에서는 승인 전 프리필을 shadow prefill로 부른다.

커밋은 원본 vLLM, attention 분리, 승인 전 프리필, 선점 기반 backfill 순서로 나뉘어 있어 각 변경을 따로 볼 수 있다. 원본에서 `.github`(CI 설정)만 제외했다.

### 5.2 설치

Python 코드만 바꾸므로 기준 버전의 미리 빌드된 바이너리를 그대로 쓴다.

```bash
uv venv --python 3.12 && source .venv/bin/activate
VLLM_USE_PRECOMPILED=1 \
VLLM_PRECOMPILED_WHEEL_COMMIT=9ed533eb4adfe48aef7e569a08daeccd2a773fed \
uv pip install -e . --torch-backend=auto
```

### 5.3 실행

방식은 환경 변수로 고른다. 아무것도 켜지 않으면 기본 vLLM이며, 두 방식을 함께 켤 수는 없다.

| 방식 | 환경 변수 |
|---|---|
| 기본 vLLM | 없음 |
| 선점 기반 backfill | `VLLM_RESEARCH_PREEMPTIVE_BACKFILL=1` |
| Pre-admission prefill | `VLLM_RESEARCH_SHADOW=1`과 아래 설정 |

```bash
# 세 방식 공통: 디코드와 프리필의 attention 분리 (FlashAttention-2에서만 적용)
export VLLM_RESEARCH_FA2_SPLIT_DECODE=1

# Pre-admission prefill
export VLLM_RESEARCH_SHADOW=1                # 승인 전 프리필, 블록 반납, 제한된 backfill
export VLLM_RESEARCH_SHADOW_TILE=128         # 청크 기준 크기
export VLLM_RESEARCH_SHADOW_TBT_SLO_MS=190   # TBT 보호 기준
# 스텝 시간 예측에 쓰는 값. 모델과 GPU마다 측정해서 정한다 (아래는 3절의 환경).
export VLLM_RESEARCH_SHADOW_STEP_MODEL=24.8469,0.00495225,0.000100663,0.101677,5.6125e-06,8.82119e-05

vllm serve Qwen/Qwen2.5-7B-Instruct --enforce-eager \
  --gpu-memory-utilization 0.85 --max-model-len 32768 --kv-offloading-size 8
```

`VLLM_PREEMPTION_LOG=<파일>`을 지정하면 세 방식 모두 선점 기록을 남긴다.

두 방식은 FCFS 스케줄링만 지원하며, pre-admission prefill은 단일 full-attention KV 캐시를 쓰는 모델만 지원한다.

### 5.4 원본과 라이선스

원본 vLLM의 안내는 [README_vLLM.md](README_vLLM.md)에 있으며, 라이선스는 원본과 같은 Apache 2.0이다.

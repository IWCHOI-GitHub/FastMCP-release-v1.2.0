# FastMCP — release v1.2.0

간단 소개  
이 저장소는 FastMCP 프로젝트의 비공개 배포판(v1.2.0)입니다. 이 릴리스는 Optuna 기반 실험 자동화 및 분석 기능을 포함합니다 (sweep runners, trial 로그, 자동 리포트 샘플 등).

주요 항목
- 태그/브랜치: `v1.2.0`, `release-v1.2.0`
- 주요 스크립트: `main.py`, `sweep_optuna.py`, `sweep.py`, `trainer.py`, `utils.py`
- 실험 로그 및 출력: `outputs/` (대용량 결과 파일은 저장소에 포함되지 않을 수 있음)
- 의존성: `requirements.txt`

빠른 시작
1. 리포지토리 복제 및 릴리스 체크아웃
```bash
git clone git@github.com:IWCHOI-GitHub/FastMCP-release-v1.2.0.git
cd FastMCP-release-v1.2.0
git checkout release-v1.2.0

가상환경 및 의존성 설치 (Windows PowerShell 예시)
python -m venv .venv
[Activate.ps1](http://_vscodecontentref_/0)
pip install -r [requirements.txt](http://_vscodecontentref_/1)

예시: 간단한 실험 실행
python [main.py](http://_vscodecontentref_/2) --dataset [spectra_train_val_test.h5](http://_vscodecontentref_/3) --model mlp --epochs 5 --batch_size 2048

Optuna sweep 실행 예시
python [sweep_optuna.py](http://_vscodecontentref_/4) --trials 20
# 또는 grid 형태의 sweep
python [sweep.py](http://_vscodecontentref_/5) --config <config-file>

중요(주의사항)

이 저장소는 비공개입니다. 접근 권한은 초대 받은 사용자만 가능합니다. 초대를 수락하려면 GitHub 알림 또는 이메일을 확인하세요.
outputs/ 디렉터리의 대용량 결과는 저장소에 포함되지 않을 수 있습니다. 특정 결과 파일이 필요하면 요청해 주세요.
실험 재현성: 사용한 커맨드와 requirements.txt, (가능하면) optuna.db 또는 outputs/ 내의 로그 파일을 함께 확인하세요.
연락처


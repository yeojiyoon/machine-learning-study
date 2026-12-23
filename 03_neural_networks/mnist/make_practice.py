"""solution/ 의 '>>> SOLUTION ~ <<< SOLUTION' 구간을 TODO로 바꿔 practice/ 를 만든다."""
import re, pathlib
src, dst = pathlib.Path("solution"), pathlib.Path("practice"); dst.mkdir(exist_ok=True)
pat = re.compile(r"^([ \t]*)# >>> SOLUTION\n.*?^[ \t]*# <<< SOLUTION\n", re.S | re.M)
for f in src.glob("*.py"):
    t = f.read_text()
    if f.name in ("common.py", "diagnostics.py") : out = t       # 보조 파일은 그대로
    else: out = pat.sub(lambda m: f"{m.group(1)}# TODO: 여기를 직접 구현하세요 (정답: solution/{f.name})\n{m.group(1)}raise NotImplementedError\n", t)
    (dst / f.name).write_text(out)
print("practice/ 생성 완료")

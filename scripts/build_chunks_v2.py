"""
검수된 Vision JSON + 기존 RAG 텍스트로 검색용 chunks_v2 생성.
주의: 공동 해설은 임의로 특정 사고유형 소유로 나누지 않고 공유 청크로 분리한다.
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "common_2023": ROOT / "rag/common_rag/common_chunks.jsonl",
    "roundabout_2025": ROOT / "rag/roundabout_rag/round_chunks.jsonl",
}
VISION_DIR = ROOT / "rag/vision/results_scenario_full_v1"
OUTPUT_ROOT = ROOT / "rag/chunks_v2"
# 사고유형별 표가 끝나고, 원문 설명이 시작되는 위치. 독립된 줄만 인정.
CONTEXT_START_RE = re.compile(r"(?m)^[ \t]*사고 상황[ \t\]]*$")


def load_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        raise FileNotFoundError(f"입력 파일이 없습니다: {path}")
    rows = []
    for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(f"JSONL 오류 {path}:{lineno}: {exc}") from exc
    return rows


def load_vision() -> tuple[dict, dict]:
    if not VISION_DIR.is_dir():
        raise FileNotFoundError(f"Vision JSON 폴더가 없습니다: {VISION_DIR}")
    rules, origin = {}, {}
    for path in sorted(VISION_DIR.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        corpus = data["corpus"]
        for rule in data["extraction"]["accidents"]:
            key = (corpus, rule["accident_code"])
            if key in rules:
                raise ValueError(f"Vision 사고유형 코드 중복: {key}")
            rules[key] = rule
            origin[key] = {"pdf_page": data["pdf_page"], "vision_json": str(path.relative_to(ROOT)).replace("\\", "/"), "validation_status": data.get("validation", {}).get("status")}
    return rules, origin


def header_positions(text: str, codes: list[str]) -> list[tuple[str, int, int]]:
    """독립된 한 줄로 나타나는 정확한 사고유형 코드의 위치를 찾는다."""
    found = []
    for code in codes:
        pat = re.compile(r"(?m)^[ \t]*" + re.escape(code) + r"[ \t]*$")
        matches = list(pat.finditer(text))
        if len(matches) != 1:
            raise ValueError(f"코드 제목 줄이 {len(matches)}개: {code}")
        found.append((code, matches[0].start(), matches[0].end()))
    return sorted(found, key=lambda x: x[1])


def split_multi(text: str, codes: list[str]) -> tuple[dict[str, str], str, str]:
    """공통 헤더 / 코드별 표 영역 / 공동 해설. 본문을 자르거나 버리지 않음."""
    marks = header_positions(text, codes)
    head = text[:marks[0][1]]
    parts = {}
    for i, (code, start, _) in enumerate(marks):
        end = marks[i+1][1] if i + 1 < len(marks) else len(text)
        parts[code] = text[start:end]
    last_code = marks[-1][0]
    match = CONTEXT_START_RE.search(parts[last_code])
    common = ""
    if match:
        common = parts[last_code][match.start():]
        parts[last_code] = parts[last_code][:match.start()]
    # 어떤 원문 문자도 유실되지 않았는지 엄격히 검사
    reconstructed = head + "".join(parts[c] for c, _, _ in marks) + common
    if reconstructed != text:
        raise AssertionError("원본 본문 분리 후 복원이 불가능합니다")
    return parts, head, common


def trim_table_from_intro(fragment: str) -> str:
    """기존 PDF 텍스트 추출의 불완전한 표를 검색 본문에서 제거.

    표의 원본 텍스트는 기존 JSONL에 그대로 있으므로 손실되지 않는다.
    재구성 청크에서는 검수된 Vision 규칙이 단일 진실 공급원이다.
    """
    markers = [
        r"(?m)^\s*기본\s*과실비율\s*$",
        r"(?m)^\s*보행자\s*기본\s*과실비율\b",
        r"(?m)^\s*보행자\s*기본\s*$",
        r"(?m)^\s*과실비율조정예시\s*$",
        r"(?m)^\s*##\s*기본 과실비율\s*$",
    ]
    ends = [m.start() for p in markers if (m := re.search(p, fragment))]
    return fragment[:min(ends)].strip() if ends else fragment.strip()


def render_rule(rule: dict) -> str:
    rows = ["## 검수된 Vision JSON 기반 기본 과실비율"]
    for fault in rule.get("base_fault", []):
        desc = f"- 당사자: {fault['party']}"
        if fault.get("scenario"):
            desc += f" | 조건: {fault['scenario']}"
        val = fault.get("value")
        desc += f" | 기본 과실: {val if val is not None else '수치 없음'}"
        if fault.get("original_value") is not None:
            desc += f" | 원문 표시: {fault['original_value']}"
        if fault.get("reference_code"):
            desc += f" | 참조 기준: {fault['reference_code']}"
        rows.append(desc)
    rows += ["", "## 검수된 Vision JSON 기반 수정요소"]
    for adj in rule.get("adjustments", []):
        val = adj.get("value")
        v = f"{val:+d}" if isinstance(val, int) else "수치 없음"
        rows.append(f"- {adj.get('party','')} | {adj.get('condition','')} | {v} | 상태: {adj.get('value_status','')}")
    if rule.get("uncertainties"):
        rows += ["", "## 추출 당시의 확인 항목", *["- " + v for v in rule["uncertainties"]]]
    return "\n".join(rows)


def record(base: dict, *, rid: str, title: str, codes: list[str], text: str, role: str, related: list[str], origin_id: str, vision=None) -> dict:
    out = {k:v for k,v in base.items() if k not in ("id", "text", "char_count", "title", "codes")}
    out.update({"id": rid, "title": title, "codes": codes, "text": text.strip(), "char_count": len(text.strip()), "chunk_role": role, "origin_chunk_id": origin_id, "related_chunk_ids": related})
    if vision:
        out.update(vision)
    return out


def create() -> tuple[dict, dict]:
    rules, origins = load_vision()
    output = defaultdict(list)
    rule_rows = []
    warnings = []
    source_codes = set()
    total_orig = 0
    for corpus, input_path in INPUTS.items():
        rows = load_jsonl(input_path)
        total_orig += len(rows)
        for base in rows:
            codes = base.get("codes") or []
            chunk_id = base["id"]
            if not codes:
                # 총설, 발간사, 법규 해설은 원문 그대로 유지
                output[corpus].append(record(base, rid=f"{corpus}__{chunk_id}", title=base["title"],codes=[],text=base["text"],role="general",related=[],origin_id=chunk_id))
                continue
            if len(codes) != len(set(codes)):
                raise ValueError(f"원본 청크에 중복 사고코드: {chunk_id}")
            for code in codes:
                k=(corpus,code)
                if k in source_codes:raise ValueError(f"여러 원본 청크에 중복 코드: {k}")
                if k not in rules:raise ValueError(f"Vision JSON에 코드 누락: {k}")
                source_codes.add(k)
            text = base["text"]
            shared_id = f"{corpus}__{chunk_id}__shared"
            if len(codes)>1:
                try:
                    pieces, head, shared = split_multi(text,codes)
                except ValueError as e:
                    # 분리에 실패한 청크를 다른 사고유형에 잘못 섞지 않기 위해 중단
                    raise ValueError(f"다중 청크 {chunk_id} 자동 분리 중단: {e}") from e
                if not shared:
                    warnings.append(f"공동 해설 경계 없음: {corpus}/{chunk_id}; 코드별 본문만 보존")
            else:
                head="";shared="";pieces={codes[0]:text}
            if shared:
                output[corpus].append(record(base,rid=shared_id,title=f"[{', '.join(codes)}] 공통 해설·법규·판례",codes=[],text=f"[공동 적용 후보: {', '.join(codes)}]\n\n{shared}",role="shared_context",related=[f"{corpus}__{code}" for code in codes],origin_id=chunk_id))
            for code in codes:
                key=(corpus,code)
                rule=rules[key]
                source_fragment=pieces[code]
                intro=trim_table_from_intro(source_fragment)
                if not intro:
                    warnings.append(f"전용 사고유형 설명이 비어 있음: {corpus}/{code}")
                # 단일 유형의 경우 기존 해설·법규·판례 텍스트를 보존한다.
                if len(codes)==1:
                    m=CONTEXT_START_RE.search(source_fragment)
                    if m:
                        intro=trim_table_from_intro(source_fragment[:m.start()])
                        exclusive_context=source_fragment[m.start():]
                    else:
                        exclusive_context=""
                else:
                    exclusive_context=""
                rel=[shared_id] if shared else []
                prolog=(f"[{base.get('source','')}]\n"+" > ".join(base.get("section_path") or [])+"\n")
                generated="\n\n".join(x for x in [prolog,f"사고유형: {code} — {rule.get('title','')}", "## 사고유형 원본 설명\n"+intro if intro else "", "## 사고 상황·해설·법규·판례 (원본)\n"+exclusive_context if exclusive_context else "",render_rule(rule),"공동 근거 청크: "+shared_id if shared else ""] if x)
                meta={**origins[key],"rule_key":f"{corpus}:{code}"}
                output[corpus].append(record(base,rid=f"{corpus}__{code}",title=f"[{code}] {rule.get('title',base['title'])}",codes=[code],text=generated,role="accident_rule",related=rel,origin_id=chunk_id,vision=meta))
                rule_rows.append({"corpus":corpus,"accident_code":code,"origin_chunk_id":chunk_id,"rule":rule,**meta})
    extra=set(rules)-source_codes
    if extra:raise ValueError(f"Vision JSON에만 존재하는 사고유형: {sorted(extra)}")
    ids=[x['id'] for rows in output.values() for x in rows]
    if len(ids)!=len(set(ids)):raise ValueError("출력 청크 ID 중복")
    for rows in output.values():
        for row in rows:
            for linked in row['related_chunk_ids']:
                if linked not in ids:raise ValueError(f"연결 대상 청크 없음: {row['id']} -> {linked}")
    report={"source_chunks":total_orig,"accident_rules":len(rule_rows),"vision_codes":len(rules),"output_chunks_by_corpus":{c:len(x) for c,x in output.items()},"output_roles":dict(Counter(x['chunk_role'] for rows in output.values() for x in rows)),"source_multi_code_chunks":sum(1 for c in INPUTS for x in load_jsonl(INPUTS[c]) if len(x.get('codes',[]))>1),"warnings":warnings}
    return {"chunks":output,"rules":rule_rows}, report


def write_output(data:dict, report:dict, dest:Path):
    dest.mkdir(parents=True,exist_ok=True)
    for corpus, rows in data["chunks"].items():
        sub=dest/corpus
        sub.mkdir(parents=True,exist_ok=True)
        with (sub/"chunks_v2.jsonl").open("w",encoding="utf-8") as f:
            for row in rows:f.write(json.dumps(row,ensure_ascii=False)+"\n")
        # Markdown은 텍스트 보기용; JSONL을 RAG 인덱싱 입력으로 사용할 것.
        md=sub/"chunks"
        md.mkdir(parents=True,exist_ok=True)
        for row in rows:
            path=md/f"{row['id']}.md"
            path.write_text("---\n"+json.dumps({k:v for k,v in row.items() if k not in ("text","char_count")},ensure_ascii=False,indent=2)+"\n---\n\n"+row['text']+"\n",encoding="utf-8")
    with (dest/"accident_rules.jsonl").open("w",encoding="utf-8") as f:
        for row in data["rules"]:f.write(json.dumps(row,ensure_ascii=False)+"\n")
    (dest/"build_report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf-8")


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--output",type=Path,default=OUTPUT_ROOT)
    parser.add_argument("--dry-run",action="store_true",help="파일 저장 없이 입력·정합성 검증")
    args=parser.parse_args()
    data,report=create()
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if not args.dry_run:
        write_output(data,report,args.output)
        print(f"\n새 청크 저장 완료: {args.output}")
    else:
        print("\nDRY RUN: 파일을 저장하지 않았습니다")

if __name__=="__main__":
    main()

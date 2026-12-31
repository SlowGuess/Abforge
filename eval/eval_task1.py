#!/usr/bin/env python3
"""Task 1 (Ablation Objective Identification) evaluator.

This is the protocol behind the paper's Task 1 Score. Each paper takes two
calls to the same OpenAI-compatible judge:

  1. Matching. The judge sees the reference focuses and the generated bullets
     and returns one-to-one matches scored 0 / 0.5 / 1. One-to-one matching is
     then enforced (higher score wins a bullet; ties go to the earlier focus).
  2. Specificity. The judge sees the generated bullets and the first 8,000
     characters of the paper context, without the references, and scores each
     bullet 0 / 0.5 / 1 for paper-specificity.

  R           = sum of kept match scores / number of reference focuses
  P_spec      = mean bullet specificity (a bullet the judge skips counts 0.5)
  paper_score = 100 * (R + 0.5 * (P_spec - 0.70))

An output with no parseable bullet gets R = 0 and P_spec = 0, and papers that
fail count as zero in the summary. count_penalty and adjusted_score are
diagnostics only.

Usage:
    JUDGE_API_BASE=https://api.openai.com/v1 JUDGE_API_KEY=... JUDGE_MODEL=... \
      python eval/eval_task1.py --input <infer.jsonl>

Re-running resumes: scored papers are skipped and failed ones are retried.

The input rows are what run_inference_local.py or eval/make_eval_input.py write:
meta, Content, gt_Candidates, infer_task1_response.

    # summary of an existing judge file, e.g. one from the data release
    python eval/eval_task1.py --summarize outputs/task1/judge_qwen4-35b-a3b/abforge.jsonl
"""

import argparse
import concurrent.futures
import json
import os
import re
import sys
import time
from pathlib import Path
from threading import Lock
from typing import Dict, List, Optional, Tuple

REWARD_DIR = Path(__file__).resolve().parents[1] / "reward"
if str(REWARD_DIR) not in sys.path:
    sys.path.append(str(REWARD_DIR))

from task1_candidate_utils import compute_count_penalty_from_env  # noqa: E402


JUDGE_TIMEOUT = 300
WORKERS = 3
SPECIFICITY_BASELINE = 0.70
CONTEXT_CHARS = 8000

JUDGE_MODEL: Optional[str] = None
JUDGE_CLIENT = None
write_lock = Lock()


# ======================== Judge prompts ========================

MATCH_PROMPT = """You are a rigorous scientific reviewer evaluating ablation objective predictions against GT focuses.

<Reference_Focuses>
{GT_OBJECTIVES}
</Reference_Focuses>

<Generated_Bullets>
{PRED_OBJECTIVES}
</Generated_Bullets>

EVALUATION PROCEDURE:
  Process the reference focuses 1..N IN ORDER. For each focus:
    1. Read the focus.
    2. Look at the UNCONSUMED candidate bullets (bullets not yet cited as primary_match by an earlier focus).
    3. For each candidate, judge whether its (Target Module + Research Question) addresses the same atomic ablation as the focus.
    4. Assign the score 0 / 0.5 / 1.0 per the rubric below. Record the bullet's integer ID in primary_match (or 0 if no bullet qualifies).
    5. A bullet picked as primary_match for the current focus is CONSUMED — do NOT cite it for any later focus.

ATOMIC ABLATION means: a single specific paper-introduced method, component, design choice, or experimental contrast (e.g., "Beam search width", "Prototype Attentive Module", "BiasNorm vs LayerNorm", "L_adv + L_unsup joint loss"). NOT a combo of abstract categories.

DUAL SIGNAL: Use BOTH the bullet's Target Module heading AND its Research Question text. TM tells you the bullet's main subject; RQ confirms (or disconfirms) it engages the focus's actual experimental concern. A bullet earns credit only when TM + RQ together point to the focus.

SCORING (v18 — tightened 0.5 + same-component 1.0):

  1.0 — ATOMIC MATCH ON SAME PAPER COMPONENT
        Award 1.0 in ANY of these cases (component identity matters more than verb identity):
          • DIRECT MATCH: TM clearly names the same atomic ablation as the focus AND RQ confirms the same experimental concern. Synonymous verbs are fine ("necessity" ≈ "contribution" ≈ "effect" ≈ "with-vs-without").
          • SINGLE-COMPONENT ATOMIZATION
            (Ex: focus="Effect of beam width on translation" ←→ TM="Beam search width" → 1.0)
          • COMPARISON ATOMIZATION: focus="A vs B" is ONE experiment; a bullet naming A, naming B, or naming the contrast all score 1.0.
            (Ex: focus="LoRA vs Fully Fine-tuning" ←→ TM="LoRA fine-tuning" with RQ about replacing full FT → 1.0)
          • JOINT COMPOSITE: focus names X AND Y as a paper-joint ablation, TM names BOTH.
            (Ex: focus="L_adv and L_unsup loss design" ←→ TM="L_adv + L_unsup joint loss" → 1.0)
          • SAME COMPONENT, DIFFERENT VALID ANGLE (v18 — NEW):
            TM names the same paper-specific component/mechanism as the focus, AND the RQ probes a different but legitimate experimental angle on that same component (sensitivity ↔ robustness ↔ necessity ↔ magnitude). The bullet must be testing the same paper artifact, just from another direction.
            (Ex: focus="Effect of Reference Corpus Size on NPM" ←→ TM="Reference Corpus Invariance" with RQ asking if model adapts when corpus is swapped → 1.0, because both ablate the reference corpus.)
            CONSTRAINT: This rule applies ONLY when the component is paper-specific (named module / mechanism / design choice). It does NOT promote generic-category bullets — "Encoder Architecture" or "Loss Function" cannot use this rule.

  0.5 — RESCUED MATCH (v18 — TIGHTENED, USE SPARINGLY)
        HARD PREREQUISITE: at least one of TM or RQ MUST mention a paper-specific term that the focus also references (a named module, mechanism, design choice, or technical detail visible in the focus or its description). If the bullet is generic enough to appear unchanged in any ML paper, score 0 — NOT 0.5. RQ keyword overlap with the focus alone is NOT sufficient — there must be paper-specific anchoring.

        Award 0.5 in the following cases (prereq must hold first):

        Case A — Vague TM rescued by precise RQ:
          TM is broader/vaguer than the focus, BUT the RQ contains a paper-specific term that locks the bullet to the focus's atomic concern.
          (Ex: focus="Effect of beam width" ←→ TM="Decoding parameter tuning" with RQ explicitly varying beam width on the paper's decoder → 0.5)

        Case B — Precise TM but generic RQ (v18 — NEW):
          TM exactly names the focus's paper-specific component, BUT the RQ is a generic template ("Is X critical for performance?" / "Does X improve results?") that adds no paper-specific detail beyond what the TM already says. The bullet shows it knows what to ablate but not how.
          (Ex: focus="MMD-based feature drift constraint" ←→ TM="MMD-based feature drift constraint" with RQ="Is the MMD constraint critical for performance?" → 0.5, because TM nails the component but RQ contributes no additional paper-specific anchor.)

        Case C — One side of TRUE joint/comparison:
          TM names ONE side of a TRUE joint ablation OR ONE side of a TRUE comparison, AND the RQ confirms the bullet IS engaging the focus's experimental point.
          (Ex: focus="Contribution of L_adv and L_unsup joint loss" ←→ TM="Adversarial loss" with RQ about removing GAN loss only → 0.5)

        Do NOT use 0.5 for "topically related" / "different aspect" / "higher abstraction" / "adjacent question" — those are 0.

  0.0 — NO MATCH. Apply 0 if ANY hold:

    (a) The bullet's Target Module is a GENERIC UMBRELLA — combines 2+ abstract method categories rather than naming paper-specific components.
        UMBRELLA examples (always 0):
          "Training Protocol and Optimization Strategy" / "Backbone Architecture and Network Design"
          "Loss Function and Regularization" / "Ablation and Sensitivity Analysis"
          "Reward and Exploration Signal Design" / "Mechanistic Analysis"
        NOT-UMBRELLA (paper-named, may qualify):
          "MeanNet and BiasNet" / "L_adv and L_unsup loss" / "Planning Algorithm (MCTS and P-UCB)"
        TEST: remove "and"/"with". Are remaining noun phrases SPECIFIC paper names? → not umbrella. Are they generic categories appearing in any paper? → umbrella.

    (b) The focus appears only inside a parenthetical enumeration "(e.g., A, B, ...)" of a bullet whose TM is about a different topic.

    (c) No unconsumed bullet specifically addresses the focus (different aspect / different component / vague catchall listing many components).

    (d) (v18 — NEW) PURE PARAPHRASE: Both TM and RQ use only generic-category phrasings that could appear in many ML papers, even if topically aligned with the focus. There is no paper-specific anchor in either field — score 0, not 0.5.

1:1 ENFORCEMENT (post-hoc by evaluator):
  After your scoring, the evaluator script keeps each bullet's pairing only with the HIGHEST-scoring focus (tie-break: earlier focus wins). If you cite the same bullet for two focuses, the lower-scoring focus will be zeroed. Follow the procedure above strictly — pick the next-best unconsumed bullet, or primary_match=0.

**Output Format (strictly this JSON, no markdown fences, no commentary):**
{{
  "matches": [
    {{"gt_id": 1, "primary_match": 3, "score": 1.0,
      "reason": "<one sentence: cite TM + RQ evidence and why this score>"}}
  ],
  "unmatched_gt": [2]
}}"""


SPEC_PROMPT = """You are a rigorous scientific reviewer. Your task is to assess the SPECIFICITY of each predicted ablation target for this particular paper. You are evaluating the (Target Module, Research Question) pair as a unit.

<Paper_Context>
(Background and methodology — ablation section removed)
{CONTENT}
</Paper_Context>

<Predicted_Bullets>
{PRED_BULLETS}
</Predicted_Bullets>

SCORING RUBRIC — evaluate each (TM, RQ) pair as a unit:

  1.0 — SPECIFIC & VALID
        The Target Module names a concrete, specific component, mechanism, or design
        choice that is directly identifiable by name in this paper's Context — NOT a
        generic category label (e.g., NOT "Training Objective", "Encoder", "Attention
        Module" without the specific design choice name).
        The Research Question asks a causally meaningful, non-trivial question about it.

  0.5 — RQ REDEEMS GENERIC TM
        The Target Module uses a generic or category-level name that alone could apply
        to many papers, BUT the Research Question is specific enough to unambiguously
        identify which exact mechanism or design choice is being targeted — the RQ
        contains paper-specific technical terms or details that are visible in the
        Context, effectively supplying the specificity the TM label lacks.
        The RQ must reference a concrete paper-specific detail; merely being detailed
        or wordy is NOT sufficient.

  0.0 — GENERIC OR INVALID
        One of the following:
          • Both TM and RQ use generic language that could appear in any similar ML
            paper without modification (e.g., TM: "Retrieval Mechanism",
            RQ: "Is the retrieval mechanism critical for performance?")
          • TM is a generic category name AND the RQ fails to identify which specific
            mechanism or design choice is being tested
          • TM contradicts or is irrelevant to this paper's described methodology
          • The prediction is entirely outside the scope of this paper

IMPORTANT: The bar for 0.5 is high — the RQ must contain a paper-specific technical
term or named design decision from the Context that uniquely identifies the target.
A generic RQ that just restates or paraphrases the TM does NOT qualify for 0.5.
When in doubt between 0.5 and 0.0, choose 0.0.

**Output Format (strictly this JSON, no markdown fences):**
{{
  "scores": [
    {{"bullet_id": 1, "score": 1.0, "reason": "<one sentence explaining why the TM names a specific component in this paper>"}},
    {{"bullet_id": 2, "score": 0.5, "reason": "<one sentence identifying the paper-specific detail in the RQ that compensates for the generic TM>"}},
    {{"bullet_id": 3, "score": 0.0, "reason": "<one sentence explaining why both TM and RQ are too generic to be paper-specific>"}},
    ...
  ]
}}"""


# ======================== IO ========================

def load_jsonl(filename):
    data = []
    if os.path.exists(filename):
        with open(filename, 'r', encoding='utf-8') as f:
            for line in f:
                try:
                    data.append(json.loads(line))
                except Exception:
                    pass
    return data


def append_to_jsonl(filename, data):
    with write_lock:
        with open(filename, 'a', encoding='utf-8') as f:
            f.write(json.dumps(data, ensure_ascii=False) + "\n")
            f.flush()


def get_title(item):
    return ((item.get("meta") or {}).get("title", "") or "").strip()


def get_done_titles(*files):
    done = set()
    for f in files:
        for d in load_jsonl(f):
            t = get_title(d)
            if t:
                done.add(t)
    return done


# ======================== Parsing ========================

_TARGET_BULLET_RE = re.compile(
    r'\n\s*(?:#{1,6}\s*)?(?:[-*]\s*)?(?:\*{1,2})?\s*Target Module\s*(?::\s*(?:\*{1,2})?|\*{1,2}\s*:)',
    re.IGNORECASE,
)
_RQ_BULLET_RE = re.compile(
    r'\n\s*(?:#{1,6}\s*)?(?:[-*]\s*)?(?:\*{1,2})?\s*Research Question\s*(?::\s*(?:\*{1,2})?|\*{1,2}\s*:)',
    re.IGNORECASE,
)


def parse_gt_objectives(gt_candidates: str) -> List[str]:
    focuses = re.findall(
        r'<Investigation_Focus>(.*?)</Investigation_Focus>',
        gt_candidates,
        re.DOTALL,
    )
    return [f.strip() for f in focuses if f.strip()]


def parse_predicted_bullets(infer_response: str) -> List[Dict[str, str]]:
    """Ordered (target_module, research_question) bullets from the <Result> block."""
    if not infer_response:
        return []
    result_match = re.search(r'<Result>(.*?)(?:</Result>|$)', infer_response, re.DOTALL)
    result_text = result_match.group(1) if result_match else infer_response

    text = "\n" + result_text
    tm_matches = list(_TARGET_BULLET_RE.finditer(text))
    rq_matches = list(_RQ_BULLET_RE.finditer(text))
    bullets: List[Dict[str, str]] = []
    for i, tm in enumerate(tm_matches):
        tm_start = tm.end()
        next_tm_start = tm_matches[i + 1].start() if i + 1 < len(tm_matches) else len(text)
        rq_in_range = next((rq for rq in rq_matches if tm_start < rq.start() < next_tm_start), None)
        if rq_in_range is None:
            continue
        tm_text = text[tm_start:rq_in_range.start()].strip().lstrip(":").strip().strip("*").strip()
        rq_text = text[rq_in_range.end():next_tm_start].strip().lstrip(":").strip().strip("*").strip()
        if len(rq_text) > 400:
            rq_text = rq_text[:400] + "..."
        bullets.append({
            "idx": len(bullets) + 1,
            "target_module": tm_text[:300],
            "research_question": rq_text,
        })
    return bullets


def format_match_bullets(bullets: List[Dict[str, str]]) -> str:
    parts = []
    for b in bullets:
        parts.append(
            f'<bullet num="{b["idx"]}">\n'
            f'<target_module>{b["target_module"]}</target_module>\n'
            f'<research_question>{b["research_question"]}</research_question>\n'
            f'</bullet>'
        )
    return "\n".join(parts)


def format_spec_bullets(bullets: List[Dict[str, str]]) -> str:
    parts = []
    for b in bullets:
        parts.append(
            f'<bullet id="{b["idx"]}">\n'
            f'<target_module>{b["target_module"]}</target_module>\n'
            f'<research_question>{b["research_question"]}</research_question>\n'
            f'</bullet>'
        )
    return "\n".join(parts) if parts else "(no bullets)"


def parse_match_response(response: str, n_gt: int, n_pred: int) -> Dict:
    """Parse the matching JSON and enforce one-to-one matches (score desc, gt asc)."""
    json_match = re.search(r'\{.*\}', response, re.DOTALL)
    if not json_match:
        return {"matches": [], "parse_error": "no JSON found"}
    try:
        result = json.loads(json_match.group(0))
    except json.JSONDecodeError as e:
        return {"matches": [], "parse_error": str(e)}

    candidates: List[Dict] = []
    for m in result.get("matches") or result.get("scores") or []:
        gt_id = m.get("gt_id")
        pred_id = m.get("primary_match")
        if pred_id is None:
            pred_id = m.get("pred_id")
        score = m.get("score", 0)
        if not isinstance(gt_id, int) or gt_id < 1 or gt_id > n_gt:
            continue
        if not isinstance(score, (int, float)):
            continue
        score = min((0.0, 0.5, 1.0), key=lambda a: abs(a - float(score)))
        if not isinstance(pred_id, int) or pred_id < 1 or pred_id > n_pred:
            pred_id = 0
            score = 0.0
        candidates.append({"gt_id": gt_id, "pred_id": pred_id, "score": score,
                           "reason": m.get("reason", "")})

    candidates.sort(key=lambda x: (-x["score"], x["gt_id"]))
    seen_gt, seen_pred, valid = set(), set(), []
    for c in candidates:
        if c["score"] <= 0 or c["pred_id"] == 0:
            continue
        if c["gt_id"] in seen_gt or c["pred_id"] in seen_pred:
            continue
        seen_gt.add(c["gt_id"])
        seen_pred.add(c["pred_id"])
        valid.append(c)
    valid.sort(key=lambda x: x["gt_id"])
    result["matches"] = valid
    return result


def parse_spec_response(response: str, n_pred: int) -> List[Dict]:
    json_match = re.search(r'\{.*\}', response, re.DOTALL)
    if not json_match:
        return []
    try:
        result = json.loads(json_match.group(0))
    except json.JSONDecodeError:
        return []
    parsed = []
    for s in result.get("scores", []):
        bid = s.get("bullet_id")
        score = s.get("score", 0)
        if not isinstance(bid, int) or bid < 1 or bid > n_pred:
            continue
        score = min((0.0, 0.5, 1.0), key=lambda a: abs(a - float(score)))
        parsed.append({"bullet_id": bid, "score": score, "reason": s.get("reason", "")})
    return parsed


def compute_paper_score(recall: float, p_spec: float) -> float:
    return 100.0 * (float(recall) + 0.5 * (float(p_spec) - SPECIFICITY_BASELINE))


# ======================== Judge API ========================

def call_judge(prompt_text: str, label: str = "") -> Optional[str]:
    tag = f"[{label}] " if label else ""
    try:
        t0 = time.time()
        response = JUDGE_CLIENT.chat.completions.create(
            model=JUDGE_MODEL,
            messages=[{"role": "user", "content": prompt_text}],
            temperature=0,
            max_tokens=int(os.environ.get("JUDGE_MAX_TOKENS", "4096")),
            timeout=JUDGE_TIMEOUT,
        )
        output = (response.choices[0].message.content or "").strip()
        elapsed = time.time() - t0
        if not output:
            print(f"  {tag}empty response ({elapsed:.1f}s)")
            return None
        print(f"  {tag}ok ({elapsed:.1f}s, {len(output)} chars)")
        return output
    except Exception as e:
        print(f"  {tag}error: {e}")
        return None


# ======================== Per-item evaluation ========================

def evaluate_item(item: dict) -> Tuple[str, dict]:
    title = get_title(item) or "?"
    tag = title[:30]
    meta = item.get("meta", {})
    try:
        gt_candidates = item.get("gt_Candidates", "")
        infer_response = item.get("infer_task1_response", "")
        if not gt_candidates or not infer_response:
            return ("FAIL", {"meta": meta, "reason": "missing gt_Candidates or infer_task1_response"})

        gt_objectives = parse_gt_objectives(gt_candidates)
        if not gt_objectives:
            return ("FAIL", {"meta": meta, "reason": "no GT objectives parsed from gt_Candidates"})
        n_gt = len(gt_objectives)

        pred_bullets = parse_predicted_bullets(infer_response)
        n_pred = len(pred_bullets)
        if not pred_bullets:
            return ("SUCCESS", {
                "meta": meta, "n_gt": n_gt, "n_pred": 0,
                "gt_objectives": gt_objectives, "pred_bullets": [],
                "matches": [], "unmatched_gt": list(range(1, n_gt + 1)),
                "n_matched_full": 0, "n_matched_partial": 0, "n_matched": 0,
                "weighted_match_sum": 0.0, "match_rate": 0.0, "recall": 0.0,
                "count_penalty": 0.0, "adjusted_score": 0.0,
                "pred_scores": [], "bullet_scores": [],
                "precision": 0.0, "p_spec": 0.0, "f_score": 0.0,
                "paper_score": compute_paper_score(0.0, 0.0),
                "eval_note": "no parseable bullets; scored as zero",
            })

        content = item.get("Content", "")
        if not content:
            return ("FAIL", {"meta": meta, "reason": "missing Content"})

        # 1) matching
        gt_block = "\n".join(f'<focus num="{i+1}">{obj}</focus>' for i, obj in enumerate(gt_objectives))
        prompt = (MATCH_PROMPT
                  .replace("{GT_OBJECTIVES}", gt_block)
                  .replace("{PRED_OBJECTIVES}", format_match_bullets(pred_bullets)))
        match_resp = call_judge(prompt, label=f"match|{tag}")
        if not match_resp:
            return ("FAIL", {"meta": meta, "reason": "matching call failed"})
        match_result = parse_match_response(match_resp, n_gt, n_pred)
        if "parse_error" in match_result:
            return ("FAIL", {"meta": meta, "reason": f"matching JSON parse error: {match_result['parse_error']}",
                             "raw_response_tail": match_resp[-500:]})
        matches = match_result.get("matches", [])
        weighted_match_sum = sum(m.get("score", 0) for m in matches)
        recall = weighted_match_sum / n_gt
        count_penalty = compute_count_penalty_from_env(n_pred)

        # 2) specificity
        prompt = (SPEC_PROMPT
                  .replace("{CONTENT}", content[:CONTEXT_CHARS])
                  .replace("{PRED_BULLETS}", format_spec_bullets(pred_bullets)))
        spec_resp = call_judge(prompt, label=f"spec|{tag}")
        if not spec_resp:
            return ("FAIL", {"meta": meta, "reason": "specificity call failed"})
        pred_scores = parse_spec_response(spec_resp, n_pred)
        if not pred_scores:
            return ("FAIL", {"meta": meta, "reason": "no specificity scores parsed",
                             "raw_response_tail": spec_resp[-300:]})
        score_map = {s["bullet_id"]: s["score"] for s in pred_scores}
        bullet_scores = [score_map.get(b["idx"], 0.5) for b in pred_bullets]
        precision = sum(bullet_scores) / n_pred
        f_score = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0

        return ("SUCCESS", {
            "meta": meta, "n_gt": n_gt, "n_pred": n_pred,
            "gt_objectives": gt_objectives, "pred_bullets": pred_bullets,
            "matches": matches, "unmatched_gt": match_result.get("unmatched_gt", []),
            "n_matched_full": sum(1 for m in matches if m.get("score", 0) >= 0.99),
            "n_matched_partial": sum(1 for m in matches if 0.3 < m.get("score", 0) < 0.99),
            "n_matched": len(matches),
            "weighted_match_sum": weighted_match_sum,
            "match_rate": recall, "recall": recall,
            "count_penalty": count_penalty,
            "adjusted_score": max(0.0, recall - count_penalty),
            "pred_scores": pred_scores, "bullet_scores": bullet_scores,
            "precision": precision, "p_spec": precision, "f_score": f_score,
            "paper_score": compute_paper_score(recall, precision),
            "raw_eval_response": match_resp,
            "raw_precision_response": spec_resp,
        })
    except Exception as e:
        return ("FAIL", {"meta": meta, "reason": f"exception: {e}"})


# ======================== Summary ========================

def print_summary(ok_results: List[Dict], fail_results: List[Dict]) -> None:
    total_n = len(ok_results) + len(fail_results)
    if total_n == 0:
        return

    def avg_with_fails(key):
        vals = [r.get(key) or 0.0 for r in ok_results]
        vals.extend([0.0] * len(fail_results))
        return sum(vals) / len(vals)

    recall = avg_with_fails("match_rate")
    p_spec = avg_with_fails("precision")
    print(f"Total scored: {total_n} ({len(ok_results)} ok + {len(fail_results)} fail counted as 0)")
    print()
    print(f"  recall (R)           = {recall:.4f}")
    print(f"  specificity (P_spec) = {p_spec:.4f}")
    print(f"  paper_score          = {compute_paper_score(recall, p_spec):.2f}   "
          f"(100 * (R + 0.5 * (P_spec - {SPECIFICITY_BASELINE:.2f})))")
    print(f"  f_score              = {avg_with_fails('f_score'):.4f}   (diagnostic)")
    print(f"  adjusted_score       = {avg_with_fails('adjusted_score'):.4f}   (diagnostic: R - count_penalty)")
    print(f"  count_penalty        = {avg_with_fails('count_penalty'):.4f}   (diagnostic)")
    pred_counts = [r.get("n_pred", 0) for r in ok_results]
    gt_counts = [r.get("n_gt", 0) for r in ok_results]
    if pred_counts:
        print()
        print(f"  n_pred mean={sum(pred_counts)/len(pred_counts):.2f}  n_gt mean={sum(gt_counts)/len(gt_counts):.2f}")


# ======================== Runner ========================

def run_eval(input_file: str, output_file: str, fail_file: str, limit: int = 0):
    items = load_jsonl(input_file)
    if limit > 0:
        items = items[:limit]
    # Failed papers are retried: the fail file only describes the latest run.
    done = get_done_titles(output_file)
    if os.path.exists(fail_file):
        os.remove(fail_file)
    pending = [it for it in items if get_title(it) not in done]

    print(f"Task 1 Eval: total={len(items)}, done={len(done)}, pending={len(pending)}, workers={WORKERS}")
    print(f"Model: {JUDGE_MODEL}")
    print(f"Input:  {input_file}")
    print(f"Output: {output_file} / {fail_file}")

    success_count = fail_count = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as executor:
        future_map = {executor.submit(evaluate_item, item): item for item in pending}
        for future in concurrent.futures.as_completed(future_map):
            item = future_map[future]
            title = get_title(item) or "?"
            try:
                status, data = future.result()
            except Exception as e:
                status, data = "FAIL", {"meta": item.get("meta", {}), "reason": f"future exception: {e}"}
            if status == "SUCCESS":
                append_to_jsonl(output_file, data)
                success_count += 1
                print(f"  [{success_count + fail_count}/{len(pending)}] {title[:50]} -> "
                      f"R={data['match_rate']:.3f} P_spec={data['precision']:.3f} "
                      f"score={data['paper_score']:.2f} ({data['n_matched']}/{data['n_gt']})")
            else:
                append_to_jsonl(fail_file, data)
                fail_count += 1
                print(f"  [{success_count + fail_count}/{len(pending)}] {title[:50]} -> FAIL: {data.get('reason', 'unknown')}")

    print(f"\n{'='*60}")
    print(f"Task 1 Eval done: {success_count} success, {fail_count} fail")
    print_summary(load_jsonl(output_file), load_jsonl(fail_file))


# ======================== Main ========================

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Evaluate Task 1 inference results with an OpenAI-compatible judge API")
    parser.add_argument("--input", help="Infer jsonl from run_inference_local.py --task 1")
    parser.add_argument("--summarize", nargs="+", metavar="JUDGE_JSONL",
                        help="Only print the summary of existing judge file(s)")
    parser.add_argument("--output", default=None,
                        help="Output jsonl (default: <input_stem>_eval_task1.jsonl)")
    parser.add_argument("--fail", default=None,
                        help="Fail jsonl (default: <output_stem>_fail.jsonl)")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--model", type=str, default=os.environ.get("JUDGE_MODEL"),
                        help="Judge model id. Defaults to JUDGE_MODEL.")
    parser.add_argument("--api-base", default=os.environ.get("JUDGE_API_BASE"),
                        help="OpenAI-compatible API base URL. Defaults to JUDGE_API_BASE.")
    parser.add_argument("--api-key", default=os.environ.get("JUDGE_API_KEY"),
                        help="API key. Defaults to JUDGE_API_KEY.")
    parser.add_argument("--timeout", type=int, default=300)
    parser.add_argument("--limit", type=int, default=0, help="Only evaluate first N records (0 = all)")
    args = parser.parse_args()

    if args.summarize:
        for path in args.summarize:
            print(f"== {path}")
            print_summary(load_jsonl(path), [])
        sys.exit(0)

    if not args.input:
        raise SystemExit("--input is required (or use --summarize)")
    if not args.api_base:
        raise SystemExit("--api-base or JUDGE_API_BASE is required")
    if not args.api_key:
        raise SystemExit("--api-key or JUDGE_API_KEY is required")
    if not args.model:
        raise SystemExit("--model or JUDGE_MODEL is required")

    from openai import OpenAI

    JUDGE_MODEL = args.model
    JUDGE_TIMEOUT = args.timeout
    JUDGE_CLIENT = OpenAI(api_key=args.api_key, base_url=args.api_base)
    WORKERS = args.workers

    if args.output is None:
        base = os.path.basename(args.input)
        stem = re.sub(r"_infer_task1\.jsonl$", "", base)
        if stem == base:
            stem = base[:-6] if base.endswith(".jsonl") else base
        args.output = os.path.join(os.path.dirname(os.path.abspath(args.input)), f"{stem}_eval_task1.jsonl")
    if args.fail is None:
        args.fail = args.output.replace(".jsonl", "_fail.jsonl")

    print(f"Config: model={JUDGE_MODEL}, api_base={args.api_base}, "
          f"workers={WORKERS}, timeout={JUDGE_TIMEOUT}s, limit={args.limit or 'all'}")
    run_eval(args.input, args.output, args.fail, limit=args.limit)

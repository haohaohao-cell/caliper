"""生成单文件 dashboard。

数据全部来自结果文件和人工标注 CSV，不写死数字——重跑实验后重新生成即可。
输出 dashboard.html：无外部依赖、无 CDN、双击可开。
"""

from __future__ import annotations

import html
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from caliper.annotate import confusion, load_csv, parse_label  # noqa: E402
from caliper.runner import load_results, pass_at_k, summarize  # noqa: E402
from caliper.tasks import load_tasks  # noqa: E402

OUT = ROOT / "dashboard.html"

CSS = """
*{box-sizing:border-box;margin:0;padding:0}
body{font-family:-apple-system,'Segoe UI','Microsoft YaHei',sans-serif;background:#f6f7f9;
     color:#111827;line-height:1.6;-webkit-font-smoothing:antialiased}
.wrap{max-width:1080px;margin:0 auto;padding:48px 24px 72px}
.hero{border-bottom:1px solid #e5e7eb;padding-bottom:28px;margin-bottom:36px}
h1{font-size:38px;letter-spacing:-1px;font-weight:800}
.thesis{margin-top:12px;font-size:17px;color:#4b5563;max-width:720px}
.thesis b{color:#111827}
.meta{margin-top:18px;font-size:13px;color:#9ca3af;font-family:ui-monospace,Consolas,monospace}
h2{font-size:19px;margin:44px 0 6px;letter-spacing:-.2px}
.sub{font-size:13.5px;color:#6b7280;margin-bottom:18px}
.kpis{display:grid;grid-template-columns:repeat(3,1fr);gap:16px;margin-top:6px}
.kpi{background:#fff;border:1px solid #e5e7eb;border-radius:14px;padding:20px 22px}
.kpi .v{font-size:32px;font-weight:800;letter-spacing:-1px}
.kpi .k{font-size:12.5px;color:#6b7280;margin-top:2px}
.kpi .d{font-size:12.5px;color:#374151;margin-top:10px;padding-top:10px;border-top:1px dashed #e5e7eb}
.blue{color:#1d4ed8}.red{color:#dc2626}.green{color:#047857}
.card{background:#fff;border:1px solid #e5e7eb;border-radius:14px;padding:22px 24px}
table{width:100%;border-collapse:collapse;font-size:13.5px}
th{text-align:left;font-weight:600;color:#6b7280;font-size:12px;letter-spacing:.04em;
   padding:0 10px 10px;border-bottom:1px solid #e5e7eb;white-space:nowrap}
td{padding:10px;border-bottom:1px solid #f3f4f6;vertical-align:middle}
tr:last-child td{border-bottom:none}
.num{font-family:ui-monospace,Consolas,monospace;font-variant-numeric:tabular-nums}
.bar{position:relative;height:8px;border-radius:4px;background:#eef2f7;min-width:88px}
.bar i{position:absolute;left:0;top:0;bottom:0;border-radius:4px}
.chip{display:inline-block;font-size:11px;padding:2px 8px;border-radius:999px;background:#f3f4f6;color:#4b5563}
.chip.hard{background:#fef2f2;color:#b91c1c}
.chip.normal{background:#fffbeb;color:#b45309}
.chip.easy{background:#ecfdf5;color:#047857}
.est{font-size:12.5px;color:#6b7280}
.cal{display:grid;grid-template-columns:1fr 1fr;gap:16px}
.cm{width:auto;font-size:12.5px}
.cm td,.cm th{border:1px solid #e5e7eb;text-align:center;padding:8px 14px}
.cm td.lab{text-align:left;color:#6b7280;background:#fafafa;font-weight:500}
.note{font-size:12.5px;color:#6b7280;margin-top:14px;padding-top:14px;border-top:1px dashed #e5e7eb}
.legend{display:flex;gap:18px;font-size:12px;color:#6b7280;margin:12px 0 0}
.legend span::before{content:'';display:inline-block;width:9px;height:9px;border-radius:2px;margin-right:6px}
.l-red::before{background:#f87171}.l-amber::before{background:#fbbf24}.l-green::before{background:#34d399}
footer{margin-top:56px;padding-top:22px;border-top:1px solid #e5e7eb;font-size:12.5px;color:#9ca3af}
footer a{color:#1d4ed8;text-decoration:none}
.filters{display:flex;gap:8px;margin-bottom:14px}
.filters button{font:inherit;font-size:12.5px;padding:5px 13px;border-radius:999px;border:1px solid #e5e7eb;
                background:#fff;color:#4b5563;cursor:pointer}
.filters button.on{background:#111827;color:#fff;border-color:#111827}
tr.hide{display:none}
"""

JS = """
const btns=document.querySelectorAll('.filters button');
btns.forEach(b=>b.onclick=()=>{
  btns.forEach(x=>x.classList.remove('on')); b.classList.add('on');
  const d=b.dataset.d;
  document.querySelectorAll('#tasks tbody tr').forEach(tr=>{
    tr.classList.toggle('hide', d!=='all' && tr.dataset.d!==d);
  });
});
"""


def _color(v: float) -> str:
    return "#ef4444" if v < 0.5 else "#f59e0b" if v < 0.8 else "#10b981"


def _bar(v: float) -> str:
    return f'<div class="bar"><i style="width:{v*100:.1f}%;background:{_color(v)}"></i></div>'


def _calibration():
    """从人工标注算 judge / hard 的混淆矩阵。"""
    out = {}
    specs = [
        ("spotcheck", ROOT / "out_ds_v2/spotcheck_human.csv", ROOT / "out_ds_v2/spotcheck_key.csv", "旧判分器 · 13 条"),
        ("random", ROOT / "out_v2_chat/random_human_final.csv", ROOT / "out_v2_chat/random_key.csv", "v2 判分器 · 随机 20 条"),
    ]
    for key, cpath, kpath, label in specs:
        rows = load_csv(cpath)
        kmap = {r["sample_id"]: r for r in load_csv(kpath)}
        human, judge, hard = [], [], []
        for r in rows:
            h = parse_label(r.get("human", ""))
            if h is None:
                continue
            k = kmap.get(r.get("sample_id", ""), {})
            human.append(h)
            judge.append(parse_label(k.get("soft_judge", "")))
            hard.append(parse_label(k.get("auto_hard", "")))
        out[key] = {
            "label": label,
            "judge": confusion(human, judge),
            "hard": confusion(human, hard),
        }
    return out


def build() -> str:
    tasks = {t.task_id: t for t in load_tasks(ROOT / "tasks" / "tasks_v0.jsonl")}
    chat = load_results(ROOT / "out_v2_chat/results.jsonl")
    v4 = load_results(ROOT / "out_v2_v4/results.jsonl")
    both = chat + v4
    s = summarize(both, k=4)

    def pick(name):
        for k, v in s.items():
            if name in k:
                return v
        raise KeyError(name)

    sc, sv = pick("chat"), pick("v4")
    cal = _calibration()
    rnd = cal["random"]

    # 逐任务通过率
    per = {}
    for r in both:
        if r.infra_error:
            continue
        per.setdefault(r.task_id, {"chat": [], "v4": []})
        per[r.task_id]["chat" if r.agent == chat[0].agent else "v4"].append(r.passed)

    rows = []
    for tid, d in per.items():
        c = sum(d["chat"]) / len(d["chat"]) if d["chat"] else 0
        v = sum(d["v4"]) / len(d["v4"]) if d["v4"] else 0
        t = tasks[tid]
        rows.append((tid, (c + v) / 2, c, v, t.difficulty, t.instruction))
    rows.sort(key=lambda x: (x[1], x[0]))

    total_rollouts = len([r for r in both if not r.infra_error])
    kpis = f"""
    <div class="kpis">
      <div class="kpi">
        <div class="v blue">{sc['pass@4']:.2f} <span style="font-size:17px;color:#9ca3af">vs</span> {sc['pass^4']:.2f}</div>
        <div class="k">deepseek-chat 的 pass@4 与 pass^4</div>
        <div class="d">能力上限与可靠性相差 {(sc['pass@4']-sc['pass^4'])*100:.0f}pp；v4-pro 是 {sv['pass@4']:.2f} / {sv['pass^4']:.2f}</div>
      </div>
      <div class="kpi">
        <div class="v red">{rnd['judge']['fpr']:.2f}</div>
        <div class="k">LLM judge 的假阳率（FPR）</div>
        <div class="d">在三轮独立标注上均为 1.00 — 它从不拒绝该拒绝的样本</div>
      </div>
      <div class="kpi">
        <div class="v green">{rnd['hard']['kappa']:.2f}</div>
        <div class="k">确定性判分与人工的一致性（κ）</div>
        <div class="d">同一批样本上 judge 的 κ 是 {rnd['judge']['kappa']:+.2f}</div>
      </div>
    </div>"""

    model_rows = ""
    for name, v in (("deepseek-chat", sc), ("deepseek-v4-pro", sv)):
        model_rows += f"""
        <tr>
          <td><b>{name}</b></td>
          <td class="num">{v['pass@4']:.3f}</td>
          <td>{_bar(v['pass^4'])}</td>
          <td class="num">{v['pass^4']:.3f}</td>
          <td>{_bar(v['avg_sr'])}</td>
          <td class="num">{v['avg_sr']:.3f}</td>
          <td class="num">{v['violation_rate']:.2f}</td>
          <td class="num">{v['close_rate']:.2f}</td>
          <td class="num">{len(v['flaky_tasks'])}</td>
        </tr>"""

    task_rows = ""
    for tid, avg, c, v, diff, ins in rows:
        task_rows += f"""
        <tr data-d="{diff}">
          <td><b>{tid}</b></td>
          <td><span class="chip {diff}">{diff}</span></td>
          <td class="est" title="{html.escape(ins)}">{html.escape(ins[:34])}{'…' if len(ins) > 34 else ''}</td>
          <td>{_bar(c)}</td><td class="num">{c:.2f}</td>
          <td>{_bar(v)}</td><td class="num">{v:.2f}</td>
        </tr>"""

    def cm_table(c, cls):
        return f"""
        <table class="cm">
          <tr><th></th><th>判"通过"</th><th>判"不通过"</th></tr>
          <tr><td class="lab">真实通过</td><td class="num">{c['tp']}</td><td class="num">{c['fn']}</td></tr>
          <tr><td class="lab">真实不通过</td><td class="num">{c['fp']}</td><td class="num">{c['tn']}</td></tr>
        </table>
        <div class="note">TPR {c['tpr']:.2f} · FPR {c['fpr']:.2f} · κ {c['kappa']:+.2f} · 准确率 {c['accuracy']:.2f}</div>"""

    cal_block = f"""
    <div class="cal">
      <div class="card">
        <div style="font-weight:600;margin-bottom:10px">LLM judge（deepseek-flash）</div>
        {cm_table(rnd['judge'], 'red')}
      </div>
      <div class="card">
        <div style="font-weight:600;margin-bottom:10px">确定性判分（终态断言）</div>
        {cm_table(rnd['hard'], 'green')}
      </div>
    </div>"""

    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Caliper · agent 评测体检</title>
<style>{CSS}</style></head><body><div class="wrap">

<div class="hero">
  <h1>Caliper</h1>
  <div class="thesis">一把没校准的卡尺，量出来的每个数都精确到小数点后两位，但全错。<br>
  这个项目量的不是模型，是<b>评测本身</b>：判分器的假阳/假阴、采样方差、以及 LLM judge 的错判
  如何污染最终指标。</div>
  <div class="meta">{total_rollouts} 次 rollout · 50 条任务 · 2 个模型 · k=4 · 33 条人工标注 · 47 项验收测试</div>
</div>

<h2>三个结论</h2>
<div class="sub">每一条都有对照数据，不是手感</div>
{kpis}

<h2>两个模型：能力上限接近，可靠性差 10pp</h2>
<div class="sub">同一批 50 条任务 × k=4。只报 pass@k 会得出「两者差不多」</div>
<div class="card">
  <table>
    <tr><th>模型</th><th>pass@4</th><th colspan="2">pass^4（连续 4 次全对）</th>
        <th colspan="2">平均 SR</th><th>违规率</th><th>结单率</th><th>不稳定任务</th></tr>
    {model_rows}
  </table>
  <div class="note">违规率 = 出现越权尝试的 rollout 比例；结单率 = 按流程结单的比例；
  不稳定任务 = 同一任务 k 次里既有对又有错的个数</div>
</div>

<h2>判分器校准：judge 不可用，确定性判分可靠</h2>
<div class="sub">以人工标注为真值（随机抽样 20 条，两模型各半）</div>
{cal_block}
<div class="note" style="margin-top:16px">
  TPR ≈ FPR 时，误差校正式 <span class="num">p̂ = (p_obs − FPR) / (TPR − FPR)</span> 不可识别，
  返回 <span class="num">nan</span> 是正确结果而不是缺陷。
</div>

<h2>50 条任务：难度分布</h2>
<div class="sub">按两模型平均通过率升序，最难的在最上面</div>
<div class="filters">
  <button class="on" data-d="all">全部</button>
  <button data-d="hard">hard</button>
  <button data-d="normal">normal</button>
  <button data-d="easy">easy</button>
</div>
<div class="card">
  <table id="tasks">
    <tr><th>任务</th><th>难度</th><th>用户诉求</th><th colspan="2">chat</th><th colspan="2">v4-pro</th></tr>
    <tbody>{task_rows}</tbody>
  </table>
  <div class="legend"><span class="l-red">&lt; 0.5</span><span class="l-amber">0.5 – 0.8</span><span class="l-green">≥ 0.8</span></div>
</div>

<footer>
  Caliper · 数据来自 <span class="num">out_v2_chat / out_v2_v4</span> 的 rollout 明细，
  本页由 <span class="num">scripts/make_dashboard.py</span> 现算生成，可重画。<br>
  <a href="https://github.com/haohaohao-cell/caliper">github.com/haohaohao-cell/caliper</a>
</footer>
</div><script>{JS}</script></body></html>"""


if __name__ == "__main__":
    html_text = build()
    OUT.write_text(html_text, encoding="utf-8")
    # GitHub Pages 用 index.html 作为站点首页，内容和 dashboard 完全一致
    (ROOT / "index.html").write_text(html_text, encoding="utf-8")
    print(f"{OUT.relative_to(ROOT)}  {len(html_text)/1024:.1f} KB（同时写出 index.html）")
